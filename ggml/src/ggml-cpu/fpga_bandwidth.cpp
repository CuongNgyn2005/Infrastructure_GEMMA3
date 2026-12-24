/*
 * Bandwidth report for the KR260 decode path, enabled by FPGA_BW_REPORT=1.
 *
 * Two independent sources are combined per decode token:
 *   - the host's own ZDMA accounting (bytes and time from START to observed completion);
 *   - the DDR controller's AXI Performance Monitor (APM), which counts real bytes on every DDR port.
 * The APM counts in hardware between graph begin and graph end, so no thread or polling is added.
 * If the APM is missing or owned by someone else, only its part of the report is dropped.
 */
#include "fpga_bandwidth.h"
#include "fpga_log.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

// Ports 1..5 use all ten 32-bit counters. Port 0 (the RPU) is not measured.
constexpr unsigned APM_PORTS         = 5;
constexpr uint32_t APM_SELECTOR0     = 0x0044;
constexpr uint32_t APM_SAMPLE_CTL    = 0x0028;
constexpr uint32_t APM_GLOBAL_IRQ    = 0x0030;
constexpr uint32_t APM_IRQ_ENABLE    = 0x0034;
constexpr uint32_t APM_IRQ_STATUS    = 0x0038;
constexpr uint32_t APM_COUNTER0      = 0x0100;
constexpr uint32_t APM_CONTROL       = 0x0300;
constexpr uint32_t APM_COUNT_ENABLE  = 0x00000001;
constexpr uint32_t APM_COUNT_RESET   = 0x00000002;
constexpr uint32_t APM_BUSY_MASK     = 0x0203030F;
constexpr uint32_t APM_OVERFLOW_MASK = 0x00001FF8;

// Each AXI slave port of the IP is 128 bits wide and clocked by pl0_ref. WEIGHT uses two ports in dual mode.
constexpr double PORT_BYTES_PER_CYCLE = 16.0;
constexpr double PL_CLOCK_FALLBACK_HZ = 333333330.0;
// 64-bit DDR4, four transfers per controller clock.
constexpr double DDR_BYTES_PER_CYCLE  = 32.0;
constexpr double DDR_CLOCK_DESIGN_HZ  = 533328000.0;
constexpr int    GROUP_TOKENS         = 32;
constexpr size_t MAX_GROUP_ROWS       = 8;

struct bw_totals_t {
    long long tokens = 0, wall_us = 0;
    fpga_bw_dma_t dma[FPGA_BW_DMA_TYPES];
    long long apm_tokens = 0, apm_us = 0;
    unsigned long long read[APM_PORTS] = {}, write[APM_PORTS] = {};

    void add(const bw_totals_t & o) {
        tokens += o.tokens;
        wall_us += o.wall_us;
        for (size_t i = 0; i < FPGA_BW_DMA_TYPES; ++i) {
            dma[i].desc += o.dma[i].desc;
            dma[i].bytes += o.dma[i].bytes;
            dma[i].busy_us += o.dma[i].busy_us;
        }
        apm_tokens += o.apm_tokens;
        apm_us += o.apm_us;
        for (unsigned p = 0; p < APM_PORTS; ++p) {
            read[p] += o.read[p];
            write[p] += o.write[p];
        }
    }
    fpga_bw_dma_t dma_total() const {
        fpga_bw_dma_t sum;
        for (const auto & d : dma) {
            sum.desc += d.desc;
            sum.bytes += d.bytes;
            sum.busy_us += d.busy_us;
        }
        return sum;
    }
};

int                      g_enabled = -1;
bool                     g_finished = false;
volatile uint32_t *      g_apm = nullptr;
size_t                   g_apm_bytes = 0;
int                      g_apm_fd = -1;
uint32_t                 g_saved_selectors[3] = {};
uint32_t                 g_saved_control = 0;
bool                     g_window_open = false;
long long                g_dropped_windows = 0;
std::string              g_apm_note;
double                   g_dma_probe_gbps = 0.0;
int                      g_weight_ports = 1;
fpga_bw_dual_t           g_dual;
bool                     g_dual_set = false;
std::vector<bw_totals_t> g_groups;

void barrier() {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}
uint32_t apm_read(uint32_t off) {
    barrier();
    const uint32_t value = g_apm[off / 4U];
    barrier();
    return value;
}
void apm_write(uint32_t off, uint32_t value) {
    barrier();
    g_apm[off / 4U] = value;
    (void) apm_read(off);
}

// Counter 2k = bytes written on port k+1 (metric 2), counter 2k+1 = bytes read (metric 3).
void apm_our_selectors(uint32_t out[3]) {
    std::copy(g_saved_selectors, g_saved_selectors + 3, out);
    for (unsigned c = 0; c < 2U * APM_PORTS; ++c) {
        const unsigned shift = (c % 4U) * 8U;
        const uint32_t field = ((c / 2U + 1U) << 5U) | (2U + c % 2U);
        out[c / 4U] = (out[c / 4U] & ~(0xFFU << shift)) | (field << shift);
    }
}

// Takes the monitor only if nobody uses it. Returns the reason in Vietnamese on refusal.
const char * apm_configure() {
    for (unsigned i = 0; i < 3U; ++i) g_saved_selectors[i] = apm_read(APM_SELECTOR0 + 4U * i);
    g_saved_control = apm_read(APM_CONTROL);
    uint32_t selectors[3];
    apm_our_selectors(selectors);
    // A run killed inside a token leaves exactly our selectors and the enable bit: reclaim that state.
    const bool ours = (g_saved_control & APM_BUSY_MASK) == APM_COUNT_ENABLE &&
                      std::equal(selectors, selectors + 3, g_saved_selectors);
    if ((!ours && (g_saved_control & APM_BUSY_MASK) != 0U) || (apm_read(APM_SAMPLE_CTL) & 3U) != 0U ||
        apm_read(APM_GLOBAL_IRQ) != 0U || apm_read(APM_IRQ_ENABLE) != 0U ||
        (!ours && apm_read(APM_IRQ_STATUS) != 0U)) {
        return "bộ đếm DDR đang được chương trình khác cấu hình";
    }
    g_saved_control &= ~APM_COUNT_ENABLE;
    apm_write(APM_CONTROL, g_saved_control);
    for (unsigned i = 0; i < 3U; ++i) {
        apm_write(APM_SELECTOR0 + 4U * i, selectors[i]);
        if (apm_read(APM_SELECTOR0 + 4U * i) != selectors[i]) return "bộ đếm DDR không nhận cấu hình";
    }
    return nullptr;
}

const char * apm_open(const char * dev, size_t bytes) {
    if (!dev || bytes <= APM_CONTROL) return "không tìm thấy bộ đếm DDR (axi-pmon 0xfd0b0000)";
    g_apm_fd = open(dev, O_RDWR | O_CLOEXEC);
    if (g_apm_fd < 0) return "không mở được bộ đếm DDR";
    if (flock(g_apm_fd, LOCK_EX | LOCK_NB) != 0) return "bộ đếm DDR đang bị chương trình khác giữ";
    const size_t page = (size_t) getpagesize();
    void * params = mmap(nullptr, page, PROT_READ, MAP_SHARED, g_apm_fd, (off_t) page);
    if (params == MAP_FAILED) return "không đọc được thông số bộ đếm DDR";
    const volatile uint32_t * p = static_cast<const volatile uint32_t *>(params);
    const bool supported = p[0] == 1U && p[1] >= APM_PORTS + 1U && p[5] >= 2U * APM_PORTS && p[6] == 32U && p[9] == 1U;
    munmap(params, page);
    if (!supported) return "bộ đếm DDR không đúng loại mong đợi";
    void * regs = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, g_apm_fd, 0);
    if (regs == MAP_FAILED) return "không ánh xạ được bộ đếm DDR";
    g_apm       = static_cast<volatile uint32_t *>(regs);
    g_apm_bytes = bytes;
    return apm_configure();
}

void apm_restore() {
    if (!g_apm) return;
    apm_write(APM_CONTROL, g_saved_control);
    const uint32_t status = apm_read(APM_IRQ_STATUS) & APM_OVERFLOW_MASK;
    if (status) apm_write(APM_IRQ_STATUS, status);
    for (unsigned i = 0; i < 3U; ++i) apm_write(APM_SELECTOR0 + 4U * i, g_saved_selectors[i]);
}

void apm_close() {
    if (g_apm) munmap(const_cast<uint32_t *>(g_apm), g_apm_bytes);
    if (g_apm_fd >= 0) close(g_apm_fd);
    g_apm    = nullptr;
    g_apm_fd = -1;
}

double read_clock_hz(const char * name) {
    const std::string path = std::string("/sys/kernel/debug/clk/") + name + "/clk_rate";
    FILE * fp = fopen(path.c_str(), "r");
    if (!fp) return 0.0;
    double hz = 0.0;
    if (fscanf(fp, "%lf", &hz) != 1) hz = 0.0;
    fclose(fp);
    return hz;
}

std::string num(double value, int digits) {
    char text[48];
    snprintf(text, sizeof(text), "%.*f", digits, value);
    return text;
}
std::string percent(double part, double whole) {
    return whole > 0.0 ? num(100.0 * part / whole, 0) + "%" : "-";
}
double gbps(double bytes, double us) {
    return us > 0.0 ? bytes / us / 1000.0 : 0.0;
}

void write_dual(FILE * fp) {
    if (!g_dual_set) return;
    fprintf(fp, "\n5) THỬ HAI KÊNH DMA LÚC KHỞI ĐỘNG (không qua IP)\n");
    if (g_dual.note) {
        fprintf(fp, "  Không đo được: %s.\n", g_dual.note);
        return;
    }
    const auto row = [](const char * name, const double (&v)[3]) {
        return std::vector<std::string>{ name, num(v[0], 2), num(v[1], 2), num(v[2], 2),
                                         num(v[2] / std::max(v[0], v[1]), 2) + " lần" };
    };
    fpga_log_table({
        { "Phép thử", "Kênh 0 (GB/s)", "Kênh 1 (GB/s)", "Cả hai (GB/s)", "Cả hai so với một" },
        row("Chỉ đọc DDR", g_dual.read_gbps),
        row("Chép DDR sang DDR", g_dual.copy_gbps),
    });
    if (g_dual.ddr_read_bytes > 0.0) {
        fprintf(fp, "  Kiểm tra chéo: hai kênh đọc %.0f MB, DDR đếm %.0f MB ở cổng 5.\n", g_dual.expected_bytes / 1e6,
                g_dual.ddr_read_bytes / 1e6);
    } else {
        fprintf(fp, "  Không có bộ đếm DDR để kiểm tra chéo.\n");
    }
}

void write_report() {
    FILE * fp = fpga_log_fp();
    if (fp == stderr) return;
    fpga_log_section("BÁO CÁO BĂNG THÔNG (FPGA_BW_REPORT=1)");
    bw_totals_t all;
    for (const auto & g : g_groups) all.add(g);
    if (all.tokens == 0) {
        fprintf(fp, "Không có token decode nào để đo.\n");
        fpga_log_finish_line(fp, true);
        return;
    }

    const double pl_hz        = read_clock_hz("pl0_ref");
    const double one_port     = (pl_hz > 0.0 ? pl_hz : PL_CLOCK_FALLBACK_HZ) * PORT_BYTES_PER_CYCLE / 1e9;
    const double port_ceiling = one_port * g_weight_ports;
    const double ddr_hz       = read_clock_hz("ddr_ref");
    const bool   ddr_hz_ok    = ddr_hz >= 400e6 && ddr_hz <= 600.1e6;
    const double ddr_ceiling  = (ddr_hz_ok ? ddr_hz : DDR_CLOCK_DESIGN_HZ) * DDR_BYTES_PER_CYCLE / 1e9;

    const fpga_bw_dma_t dma       = all.dma_total();
    const double        tokens    = (double) all.tokens;
    const double        port_gbps = gbps((double) dma.bytes, (double) dma.busy_us);
    const double        dma_share = all.wall_us > 0 ? 100.0 * (double) dma.busy_us / (double) all.wall_us : 0.0;
    const bool          have_apm  = all.apm_tokens > 0;
    double port_read[APM_PORTS], port_write[APM_PORTS], read_sum = 0.0, write_sum = 0.0;
    for (unsigned p = 0; p < APM_PORTS; ++p) {
        read_sum += port_read[p] = gbps((double) all.read[p], (double) all.apm_us);
        write_sum += port_write[p] = gbps((double) all.write[p], (double) all.apm_us);
    }
    const double ddr_gbps = read_sum + write_sum;

    fprintf(fp, "Đo trên %lld token decode, trung bình %.1f ms/token. 1 GB/s = 1 tỷ byte mỗi giây.\n\n", all.tokens,
            (double) all.wall_us / tokens / 1000.0);

    fprintf(fp, "1) TÓM TẮT: ĐANG DÙNG BAO NHIÊU SO VỚI TRẦN\n");
    fpga_log_table({
        { "Chặng", "Đo được (GB/s)", "Trần lý thuyết (GB/s)", "Mức dùng" },
        { "Cổng vào IP, lúc DMA đang chạy", num(port_gbps, 2), num(port_ceiling, 2), percent(port_gbps, port_ceiling) },
        { "DDR, trung bình cả token", have_apm ? num(ddr_gbps, 2) : "không đo được", num(ddr_ceiling, 2),
          have_apm ? percent(ddr_gbps, ddr_ceiling) : "-" },
    });
    if (g_dma_probe_gbps > 0.0) {
        fprintf(fp, "  Thử riêng bộ DMA (chép DDR sang DDR, không qua IP) lúc khởi động: %.2f GB/s\n", g_dma_probe_gbps);
    }
    fprintf(fp, "  DMA chạy %.1f ms trong mỗi token, tức %.0f%% thời gian của token.\n\n",
            (double) dma.busy_us / tokens / 1000.0, dma_share);

    const double port_use = 100.0 * port_gbps / port_ceiling;
    const double ddr_use  = 100.0 * ddr_gbps / ddr_ceiling;
    fprintf(fp, "  KẾT LUẬN: ");
    if (have_apm && ddr_use >= 70.0) {
        fprintf(fp, "DDR đã gần trần.\n\n");
    } else if (port_use >= 90.0) {
        fprintf(fp, "cổng vào IP đã gần trần khi DMA chạy.%s\n\n",
                have_apm ? " DDR vẫn còn dư." : " Chưa biết mức dùng DDR.");
    } else {
        fprintf(fp, "khi DMA chạy, cổng vào IP vẫn chưa đầy.%s\n\n",
                have_apm ? " DDR cũng còn dư." : " Chưa biết mức dùng DDR.");
    }

    fprintf(fp, "2) DMA CHỞ GÌ TRONG MỖI TOKEN\n");
    static const char * const names[FPGA_BW_DMA_TYPES] = { "Activation", "Weight nạp ngay", "Scale",
                                                           "Kết quả từ IP về DDR", "Weight nạp trước" };
    std::vector<std::vector<std::string>> rows = {
        { "Dữ liệu", "MB", "Số lệnh DMA", "Thời gian (ms)", "Tốc độ (GB/s)", "So với trần cổng" }
    };
    const auto dma_row = [&](const char * name, const fpga_bw_dma_t & d, double ceiling) {
        const double rate = gbps((double) d.bytes, (double) d.busy_us);
        rows.push_back({ name, num((double) d.bytes / tokens / 1e6, 1), num((double) d.desc / tokens, 0),
                         num((double) d.busy_us / tokens / 1000.0, 1), num(rate, 2), percent(rate, ceiling) });
    };
    for (const size_t i : { 4U, 1U, 2U, 3U, 0U }) dma_row(names[i], all.dma[i], i == 4U || i == 1U ? port_ceiling : one_port);
    dma_row("Tổng", dma, port_ceiling);
    fpga_log_table(rows);

    fprintf(fp, "\n3) AI ĐANG DÙNG DDR (trung bình cả token)\n");
    if (have_apm) {
        const auto ddr_row = [&](const char * name, double rd, double wr) {
            return std::vector<std::string>{ name, num(rd, 2), num(wr, 2), num(rd + wr, 2), percent(rd + wr, ddr_ceiling) };
        };
        fpga_log_table({
            { "Nguồn", "Đọc (GB/s)", "Ghi (GB/s)", "Cộng (GB/s)", "So với trần DDR" },
            ddr_row("CPU (cổng DDR 1 và 2)", port_read[0] + port_read[1], port_write[0] + port_write[1]),
            ddr_row("DMA (cổng DDR 5)", port_read[4], port_write[4]),
            ddr_row("Khác (cổng DDR 3 và 4)", port_read[2] + port_read[3], port_write[2] + port_write[3]),
            ddr_row("Tổng", read_sum, write_sum),
        });
        double sent = 0.0;
        for (const size_t i : { 0U, 1U, 2U, 4U }) sent += (double) all.dma[i].bytes;
        fprintf(fp, "  Kiểm tra chéo: DMA gửi %.0f MB/token, DDR đếm %.0f MB/token đọc ở cổng 5.\n", sent / tokens / 1e6,
                (double) all.read[4] / (double) all.apm_tokens / 1e6);
    } else {
        fprintf(fp, "  Không đo được: %s.\n", g_apm_note.empty() ? "không có lượt đo hợp lệ" : g_apm_note.c_str());
    }
    if (g_dropped_windows > 0) fprintf(fp, "  Bỏ %lld lượt đo DDR không hợp lệ.\n", g_dropped_windows);

    fprintf(fp, "\n4) DIỄN BIẾN THEO THỜI GIAN\n");
    rows = { { "Token decode", "ms/token", "Cổng IP lúc DMA chạy (GB/s)", "DDR đọc (GB/s)", "DDR ghi (GB/s)" } };
    const size_t merge = (g_groups.size() + MAX_GROUP_ROWS - 1U) / MAX_GROUP_ROWS;
    long long    first = 1;
    for (size_t i = 0; i < g_groups.size(); i += merge) {
        bw_totals_t g;
        for (size_t k = i; k < std::min(i + merge, g_groups.size()); ++k) g.add(g_groups[k]);
        const fpga_bw_dma_t d = g.dma_total();
        double rd = 0.0, wr = 0.0;
        for (unsigned p = 0; p < APM_PORTS; ++p) {
            rd += gbps((double) g.read[p], (double) g.apm_us);
            wr += gbps((double) g.write[p], (double) g.apm_us);
        }
        rows.push_back({ std::to_string(first) + " - " + std::to_string(first + g.tokens - 1),
                         num((double) g.wall_us / (double) g.tokens / 1000.0, 1),
                         num(gbps((double) d.bytes, (double) d.busy_us), 2), g.apm_tokens ? num(rd, 2) : "-",
                         g.apm_tokens ? num(wr, 2) : "-" });
        first += g.tokens;
    }
    fpga_log_table(rows);
    write_dual(fp);

    fprintf(fp, "\nCách tính trần:\n");
    fprintf(fp, "  Cổng vào IP = %d cổng x 16 byte x %.2f MHz%s\n", g_weight_ports, (pl_hz > 0.0 ? pl_hz : PL_CLOCK_FALLBACK_HZ) / 1e6,
            pl_hz > 0.0 ? " (xung đọc trên board)" : " (không đọc được xung, dùng giá trị đã biết)");
    fprintf(fp, "  DDR         = 8 byte x %.0f MT/s%s\n", (ddr_hz_ok ? ddr_hz : DDR_CLOCK_DESIGN_HZ) * 4.0 / 1e6,
            ddr_hz_ok ? " (xung đọc trên board)" : " (theo thiết kế Vivado, chưa đọc được trên board)");
    fpga_log_finish_line(fp, true);
}

} // namespace

bool fpga_bw_enabled() {
    if (g_enabled < 0) {
        const char * env = getenv("FPGA_BW_REPORT");
        g_enabled = env && !strcmp(env, "1") ? 1 : 0;
    }
    return g_enabled == 1;
}

void fpga_bw_start(const char * apm_dev, size_t apm_bytes, int weight_ports) {
    g_weight_ports = weight_ports;
    if (!fpga_bw_enabled() || g_apm_fd >= 0) return;
    const char * reason = apm_open(apm_dev, apm_bytes);
    if (reason) {
        g_apm_note = reason;
        apm_close();
    }
}

void fpga_bw_set_dma_probe(double ddr_to_ddr_gbps) {
    g_dma_probe_gbps = ddr_to_ddr_gbps;
}

void fpga_bw_set_dual_probe(const fpga_bw_dual_t & result) {
    g_dual     = result;
    g_dual_set = true;
}

bool fpga_bw_probe_begin() {
    fpga_bw_token_begin(true);
    return g_window_open;
}

double fpga_bw_probe_end() {
    g_window_open = false;
    apm_write(APM_CONTROL, g_saved_control);
    const unsigned counter = 2U * (APM_PORTS - 1U) + 1U;  // port 5, bytes read
    return apm_read(APM_IRQ_STATUS) == 0U ? (double) apm_read(APM_COUNTER0 + 0x10U * counter) : 0.0;
}

void fpga_bw_token_begin(bool decode) {
    if (!fpga_bw_enabled() || !g_apm || !decode) return;
    const uint32_t status = apm_read(APM_IRQ_STATUS) & APM_OVERFLOW_MASK;
    if (status) apm_write(APM_IRQ_STATUS, status);
    apm_write(APM_CONTROL, g_saved_control | APM_COUNT_RESET);
    apm_write(APM_CONTROL, g_saved_control);
    apm_write(APM_CONTROL, g_saved_control | APM_COUNT_ENABLE);
    g_window_open = true;
}

void fpga_bw_token_end(bool decode, long long wall_us, const fpga_bw_dma_t (&dma)[FPGA_BW_DMA_TYPES]) {
    if (!fpga_bw_enabled()) return;
    bw_totals_t token;
    if (g_window_open) {
        g_window_open = false;
        apm_write(APM_CONTROL, g_saved_control);
        if (apm_read(APM_IRQ_STATUS) != 0U) {
            ++g_dropped_windows;
        } else {
            for (unsigned p = 0; p < APM_PORTS; ++p) {
                token.write[p] = apm_read(APM_COUNTER0 + 0x10U * (2U * p));
                token.read[p]  = apm_read(APM_COUNTER0 + 0x10U * (2U * p + 1U));
            }
            token.apm_tokens = 1;
            token.apm_us     = wall_us;
        }
    }
    if (!decode || wall_us <= 0) return;
    token.tokens  = 1;
    token.wall_us = wall_us;
    std::copy(dma, dma + FPGA_BW_DMA_TYPES, token.dma);
    if (g_groups.empty() || g_groups.back().tokens >= GROUP_TOKENS) g_groups.emplace_back();
    g_groups.back().add(token);
}

void fpga_bw_finish() {
    if (!fpga_bw_enabled() || g_finished) return;
    g_finished = true;
    apm_restore();
    apm_close();
    write_report();
}
