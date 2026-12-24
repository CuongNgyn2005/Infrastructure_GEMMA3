#!/usr/bin/env python3
"""TASK R early load: runs the production tile loop, early-load block, submit, drain and result reads against
emulated ZDMA channels 0/1/2 and an IP that computes every row from the WEIGHT, ACT, PARAM and scratch bytes it
holds. With FPGA_EARLY_LOAD=0 the register and DMA trace is compared access by access with 7e1d2db."""

import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REL = "ggml/src/ggml-cpu/fpga_host.cpp"
SOURCE = (ROOT / REL).read_text(encoding="utf-8")
BASE = subprocess.run(["git", "-C", str(ROOT), "show", "7e1d2db:" + REL], check=True, capture_output=True,
                      text=True, encoding="utf-8").stdout
EARLY_BEGIN = "// ===== Early load ====="
EARLY_END = "// ===== 11. Scheduler ====="


def definition(signature, source):
    """Text of the definition whose signature starts with this; declarations are skipped."""
    start = source.index(signature)
    while source.find(";", start) < source.index("{", start):
        start = source.index(signature, start + 1)
    brace = source.index("{", start)
    depth = 0
    for pos in range(brace, len(source)):
        depth += (source[pos] == "{") - (source[pos] == "}")
        if depth == 0:
            return source[start:pos + 1]
    raise AssertionError(signature)


def typedef(name, source):
    end = source.index("} " + name + ";")
    return source[source.rindex("typedef struct {", 0, end):end] + "} " + name + ";\n"


def between(begin, end, source):
    i = source.index(begin)
    return source[i:source.index(end, i)]


# ----- source-order checks -----
init = definition("int fpga_init(void)", SOURCE)
assert init.index("fpga_dual_weight_capture_base();") < init.index("fpga_early_load_init();") < \
    init.index("fpga_p2_pack_worker_start()"), "init order"
cleanup = definition("void fpga_cleanup(void)", SOURCE)
assert cleanup.index("fpga_p2_pack_worker_stop()") < cleanup.index("fpga_early_load_close();") < \
    cleanup.index("// Dual weight port: drain channel 1") < cleanup.index("munmap(g_vpu_map_base"), "cleanup order"
assert cleanup.index("fpga_ip_timer_log();") < cleanup.index('fpga_early_log("EARLY_LOAD_TOTAL"')
assert '"FPGA_EARLY_LOAD"' in definition("static void fpga_report_ignored_env()", SOURCE)
assert 'fpga_early_log("EARLY_LOAD"' in definition("static bool fpga_token_timing_emit(int next_graph_seq,", SOURCE)
assert "g_early_graph = {};" in definition("static void fpga_token_timing_reset(void)", SOURCE)
early_block = between(EARLY_BEGIN, EARLY_END, SOURCE)
assert "g_dma->" not in early_block and "g_dma1" not in early_block, "the early block must not touch channel 0/1"

PRELUDE = r'''
#include <fcntl.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "quants.h"

// A register with side effects: the emulated channels see every access.
struct Reg {
    uint32_t v;
    Reg() = default;
    explicit Reg(uint64_t x) : v((uint32_t) x) {}
    operator uint32_t() const volatile;
    void operator=(uint32_t value) volatile;
};
static std::string g_log;
static uint32_t log_value(const volatile Reg & r) { return (uint32_t) r; }
static const char * log_value(const char * s) { return s; }
template <class T> static T log_value(const T & v) { return v; }
template <class... T> static void fpga_log_line(bool, const char * tag, bool, const char * fmt, const T &... args) {
    char text[1024];
    snprintf(text, sizeof(text), fmt, log_value(args)...);
    g_log += std::string("[") + tag + "] " + text + "\n";
}
static void fpga_log_line(bool, const char * tag, bool, const char * text) {
    g_log += std::string("[") + tag + "] " + text + "\n";
}
template <class... T> [[noreturn]] static void fpga_fatal(const char * msg, const T &...) { throw std::runtime_error(msg); }

// From fpga_q8_pack.cpp, linked in.
bool fpga_pack_direct_weight_pair_range(volatile uint32_t *, const struct ggml_tensor *, const void *, int64_t, int64_t,
                                        int, int, int, size_t, size_t, bool, size_t *);
void fpga_q8_pack_set_split_pairs(bool enable);
'''

STATE = r'''
using block_q8_0_t = block_q8_0;
enum { FPGA_BOTTLENECK_CATEGORY_COUNT = 5 };
static dma_ctrl            g_regs0, g_regs1, g_regs2;
static volatile dma_ctrl * g_dma = &g_regs0;
static std::vector<uint64_t> g_ddr_mem((8U << 20) / 8U), g_vpu_mem((4U << 20) / 8U);
static uint8_t * g_ddr = reinterpret_cast<uint8_t *>(g_ddr_mem.data());
static uint8_t * g_vpu = reinterpret_cast<uint8_t *>(g_vpu_mem.data());
static size_t    g_ddr_map_size = 8U << 20, g_vpu_map_size = 4U << 20;
static const size_t    g_zdma_max_transfer_bytes = FPGA_DEFAULT_ZDMA_MAX_TRANSFER_BYTES;
static const long long g_dma_timeout_us = 2000;   // emulated microseconds
static const long long g_ip_timeout_us  = 5000;
static bool g_dma_mapped = true, g_vpu_pingpong_supported = true, g_vpu_descriptor_supported = true;
static bool g_spu_q8_scale_stream_supported = true, g_p2_init_requested = true, g_p2_pack_dma_pipeline_enabled = true;
static int  g_vpu_max_rows = 8, g_vpu_max_beats = 128, g_packed_q8_max_blocks = 54, g_packed_q8_result_words = 1 << 16;
static int  g_current_seq_pos = 7;
static uint32_t  g_spu_stream_status = 0;
static long long g_pl_scale_stream_drops = 0, g_pl_scale_stream_errors = 0, g_p2_pack_dma_pipeline_consumed_jobs = 0;
static uint64_t  g_p2_act_bank_reused_jobs = 0, g_p2_act_bank_avoided_bytes = 0, g_p2_weight_residency_epoch = 1;

// The clock moves only on register accesses, so equal access sequences give equal traces.
static long long g_ns = 1000000;
static long long now_us() { return g_ns / 1000; }
static long long monotonic_now_us() { return g_ns / 1000; }
static long long monotonic_now_ns() { return g_ns; }
static void mmio_fence() {}
static bool dma_is_mapped() { return g_dma_mapped; }
static bool vpu_is_mapped() { return true; }
static bool ddr_is_mapped() { return true; }
static bool p2_physical_ddr_mapping_active() { return true; }
enum class fpga_mapping_kind { UIO_PHYSICAL };
static fpga_mapping_kind g_ddr_mapping_kind = fpga_mapping_kind::UIO_PHYSICAL;
static const char * fpga_mapping_kind_name(fpga_mapping_kind) { return "uio"; }
static void zdma_dump(const char *) {}
static void zdma_format_error_mask(uint32_t, char * out, size_t) { out[0] = 0; }
static void fpga_dma_profile_observe(bool, bool, bool) {}
struct fpga_dma_profile_transfer {
    fpga_dma_profile_transfer(const char *, size_t) {}
    void launch() {}
    void success() {}
};

// ----- emulated PL memories, IP and ZDMA channels -----
static constexpr size_t MAT_ROWS = 256, MAT_BEATS = 128;
static std::vector<uint8_t> g_mat[2] = { std::vector<uint8_t>(MAT_ROWS * MAT_BEATS * 16U),
                                         std::vector<uint8_t>(MAT_ROWS * MAT_BEATS * 16U) };
static uint8_t g_act[2][0x4000];
static std::vector<std::string> g_trace;
static bool g_tracing = false;

struct xfer_t { uint64_t src, dst; uint32_t bytes; };
struct chan_t {
    bool busy = false, weight = false;
    long long deadline = 0;
    std::vector<xfer_t> moves;
    std::vector<std::vector<uint8_t>> snap;  // source bytes at START: they must not change until completion
};
static chan_t    g_ch[3];
static long long g_ch_ns[3] = { 20000, 18000, 2000 };
static int       g_ch_starts[3];
struct ip_t {
    bool running = false, done = false;
    long long deadline = 0, launch_ns = 0;
    uint32_t rows = 0, cb = 0, job = 0, done_job = 0;
    int bank = 0, done_bank = 0;
};
static ip_t      g_ip;
static long long g_ip_ns = 0;        // compute time of the IP
static long long g_believed_us = 0;  // ip_compute_us the host believes
struct start_t { uint32_t job; int bank; };
static std::vector<start_t> g_starts_log;

// H1/H6/cadence bookkeeping.
static int       g_bank_event = 0;  // 1 last REG_BANK access was a write, 2 a readback after a write
static bool      g_early_on = false, g_prefetch_load = false, g_no_pl_write = false, g_count_reads = false;
static int       g_prefetch_loads = 0, g_load_reads = 0, g_max_load_reads = 0, g_busy_polls = 0;
static bool      g_prev_poll_busy = false;
static long long g_prev_poll_ns = 0;

// Fault injection.
static int  g_ch2_fault = 0;  // 1 AXI error, 2 EN clears without DONE, 3 EN stuck, 4 short byte count, 5 bad data
static bool g_inject_reject = false, g_corrupt_bank_pre = false, g_corrupt_bank_post = false;
static bool g_faulted = false;
static int  g_starts_at_fault = 0;
static void fault_now() { if (!g_faulted) { g_faulted = true; g_starts_at_fault = (int) g_starts_log.size(); } }
static uint32_t bank_fault(bool & armed) {  // flips bit 0 of one early-load REG_BANK readback
    if (!armed) return 0U;
    armed = false;
    fault_now();
    return 1U;
}

static uint32_t & vreg(uint32_t off) { return *reinterpret_cast<uint32_t *>(g_vpu + off); }
static uint8_t * ddr_bus(uint64_t phys, size_t bytes) {
    assert(phys >= DDR_BASE_PHYS && phys - DDR_BASE_PHYS + bytes <= g_ddr_map_size);
    return g_ddr + (phys - DDR_BASE_PHYS);
}
static uint8_t * vpu_bus(uint64_t phys, size_t bytes) {
    assert(phys >= LMM_BASE_PHYS && phys - LMM_BASE_PHYS + bytes <= g_vpu_map_size);
    return g_vpu + (phys - LMM_BASE_PHYS);
}
static bool is_ddr(uint64_t phys) { return phys >= DDR_BASE_PHYS && phys < DDR_BASE_PHYS + g_ddr_map_size; }
static uint64_t fnv(const void * p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ULL;
    return h;
}
static int64_t q16_of(const void * w, const void * act, size_t bytes, const void * scale, const void * scratch) {
    uint64_t h = fnv(w, bytes, 1469598103934665603ULL);
    h = fnv(act, bytes, h);
    h = fnv(scale, 64, h);
    h = fnv(scratch, 16, h);
    return (int64_t) (h % 2000001ULL) - 1000000;
}
static int weight_kind(uint64_t dst, uint32_t bytes) {  // 0 legacy, 1 even, 2 odd (port 2), -1 not WEIGHT
    if (dst >= DUAL_P2_ODD_PHYS && dst + bytes <= DUAL_P2_ODD_PHYS + DUAL_WINDOW_BYTES) return 2;
    const uint64_t even = LMM_BASE_PHYS + WEIGHT_EVEN_IP_OFF, legacy = LMM_BASE_PHYS + WEIGHT_BASE;
    if (dst >= even && dst + bytes <= even + DUAL_WINDOW_BYTES) return 1;
    if (dst >= legacy && dst + bytes <= legacy + 0x80000U) return 0;
    return -1;
}
static void deliver(const xfer_t & x, const uint8_t * data) {
    if (is_ddr(x.dst)) { memcpy(ddr_bus(x.dst, x.bytes), data, x.bytes); return; }
    const int bank = (int) (vreg(REG_BANK) & 1U);
    if (x.dst >= LMM_BASE_PHYS + ACT_BASE && x.dst + x.bytes <= LMM_BASE_PHYS + ACT_BASE + sizeof(g_act[0])) {
        memcpy(g_act[bank] + (x.dst - LMM_BASE_PHYS - ACT_BASE), data, x.bytes);
        return;
    }
    const int kind = weight_kind(x.dst, x.bytes);
    if (kind < 0) { memcpy(vpu_bus(x.dst, x.bytes), data, x.bytes); return; }  // PARAM
    const uint64_t base = kind == 2 ? DUAL_P2_ODD_PHYS :
                          LMM_BASE_PHYS + (kind == 1 ? WEIGHT_EVEN_IP_OFF : WEIGHT_BASE);
    const uint32_t cb = vreg(REG_COL_BEATS);
    assert(cb > 0U && cb <= MAT_BEATS);
    for (uint32_t j = 0; j < x.bytes / 16U; ++j) {
        const size_t i = (size_t) ((x.dst - base) / 16U) + j;
        const size_t t = i >> 1U, q = t / cb, beat = t % cb;
        const size_t pair = kind == 0 ? q : kind == 1 ? 2U * q : 2U * q + 1U;
        const size_t row = 2U * pair + (i & 1U);
        assert(row < MAT_ROWS);
        memcpy(&g_mat[bank][(row * MAT_BEATS + beat) * 16U], data + 16U * j, 16U);
    }
    if (kind == 1) vreg(REG_DUAL_P1_EVEN_BEATS) += x.bytes / 16U;
    if (kind == 2) vreg(REG_DUAL_P2_BEATS) += x.bytes / 16U;
}
static dma_ctrl & chan_regs(int ch) { return ch == 0 ? g_regs0 : ch == 1 ? g_regs1 : g_regs2; }
static uint64_t pair64(const Reg & lo, const Reg & hi) { return (uint64_t) lo.v | ((uint64_t) hi.v << 32); }
static bool weight_load_busy() { return g_ch[1].busy || (g_ch[0].busy && g_ch[0].weight); }

static void ip_finish() {
    const size_t bytes = (size_t) g_ip.cb * 16U;
    const uint8_t * scale = g_vpu + SPU_PARAM_BASE + (uint32_t) g_ip.bank * P3_BANK_BYTES;
    const uint8_t * scratch = g_vpu + SPU_SCRATCH_BASE + (uint32_t) g_ip.bank * P3_BANK_BYTES;
    for (uint32_t r = 0; r < g_ip.rows; ++r) {
        const int64_t q16 = q16_of(&g_mat[g_ip.bank][(size_t) r * MAT_BEATS * 16U], g_act[g_ip.bank], bytes, scale, scratch);
        const uint64_t low = (uint64_t) r | ((uint64_t) q16 << 16), high = ((uint64_t) q16 >> 48) & 0xFFFFU;
        memcpy(g_vpu + SPU_OUT_BASE + r * 16U, &low, 8);
        memcpy(g_vpu + SPU_OUT_BASE + r * 16U + 8U, &high, 8);
    }
    vreg(REG_SPU_STREAM_COUNT) += g_ip.rows * (g_ip.cb / VPU_BLOCK_BEATS);
    vreg(REG_SPU_STREAM_DONE) += 1U;
    vreg(REG_SPU_STREAM_OUT) += g_ip.rows;
    vreg(REG_SPU_STREAM_LAST_JOB)  = g_ip.job;
    vreg(REG_SPU_STREAM_LAST_BANK) = (uint32_t) g_ip.bank;
    g_ip.running = false;
    g_ip.done = true;
    g_ip.done_bank = g_ip.bank;
    g_ip.done_job = g_ip.job;
}
static void ip_start() {
    assert(!g_ip.running && !g_ip.done);
    for (int ch = 0; ch < 3; ++ch) assert(!g_ch[ch].busy && chan_regs(ch).ZDMA_CH_CTRL2.v == 0U);  // H5, H8
    g_ip.rows = vreg(REG_ROWS);
    g_ip.cb = vreg(REG_COL_BEATS);
    assert(vreg(REG_COLS) == g_ip.cb * 16U && g_ip.rows > 0U && g_ip.rows <= MAT_ROWS);
    g_ip.bank = (int) (vreg(REG_BANK) & 1U);
    g_ip.job = vreg(REG_JOB_ID);
    g_ip.running = true;
    g_ip.launch_ns = g_ns;
    g_ip.deadline = g_ns + g_ip_ns;
    g_starts_log.push_back({ g_ip.job, g_ip.bank });
}
static void ch_finish(int ch) {
    chan_t & c = g_ch[ch];
    dma_ctrl & r = chan_regs(ch);
    c.busy = false;
    const int fault = ch == 2 ? g_ch2_fault : 0;
    if (fault == 1) { r.ZDMA_CH_ISR.v |= 0x200U; r.ZDMA_CH_CTRL2.v = 0U; fault_now(); return; }
    if (fault == 2) { r.ZDMA_CH_CTRL2.v = 0U; fault_now(); return; }
    if (fault == 3) { fault_now(); return; }
    for (size_t i = 0; i < c.moves.size(); ++i) {
        const xfer_t & x = c.moves[i];
        const uint8_t * now = is_ddr(x.src) ? ddr_bus(x.src, x.bytes) : vpu_bus(x.src, x.bytes);
        assert(memcmp(now, c.snap[i].data(), x.bytes) == 0);  // nobody wrote what the channel was reading
        deliver(x, c.snap[i].data());
        r.ZDMA_CH_TOTAL_BYTE.v += x.bytes;
    }
    if (fault == 4) { r.ZDMA_CH_TOTAL_BYTE.v -= 16U; fault_now(); }
    if (fault == 5) ddr_bus(c.moves[0].dst, 16U)[5] ^= 0x40U;
    if (ch == 1 && g_inject_reject && g_prefetch_load) { vreg(REG_DUAL_P2_REJECTS) += 1U; fault_now(); }
    if (ch == 2) g_no_pl_write = false;  // H6 window closed: X is in DDR
    r.ZDMA_CH_ISR.v |= 0x400U;
    r.ZDMA_CH_CTRL2.v = 0U;
}
static void advance() {
    g_ns += 100;
    if (g_ip.running && g_ns >= g_ip.deadline) ip_finish();
    for (int ch = 0; ch < 3; ++ch) if (g_ch[ch].busy && g_ns >= g_ch[ch].deadline) ch_finish(ch);
}
static void ch_start(int ch) {
    chan_t & c = g_ch[ch];
    dma_ctrl & r = chan_regs(ch);
    assert(!c.busy);
    c.moves.clear();
    c.snap.clear();
    if (r.ZDMA_CH_CTRL0.v == 0x80U) {
        assert(r.ZDMA_CH_SRC_DSCR_WORD2.v == r.ZDMA_CH_DST_DSCR_WORD2.v);
        c.moves.push_back({ pair64(r.ZDMA_CH_SRC_DSCR_WORD0, r.ZDMA_CH_SRC_DSCR_WORD1),
                            pair64(r.ZDMA_CH_DST_DSCR_WORD0, r.ZDMA_CH_DST_DSCR_WORD1), r.ZDMA_CH_SRC_DSCR_WORD2.v });
    } else {
        assert(ch == 0 && r.ZDMA_CH_CTRL0.v == 0xC0U);
        const uint64_t s = pair64(r.ZDMA_CH_SRC_START_LSB, r.ZDMA_CH_SRC_START_MSB);
        const uint64_t d = pair64(r.ZDMA_CH_DST_START_LSB, r.ZDMA_CH_DST_START_MSB);
        for (int i = 0; ; ++i) {
            assert(i < 4);
            uint32_t a[4], b[4];
            memcpy(a, ddr_bus(s + 16U * i, 16), 16);
            memcpy(b, ddr_bus(d + 16U * i, 16), 16);
            assert(b[3] == 0U && a[2] == b[2] && (a[3] == 0U || a[3] == 0x10U));
            c.moves.push_back({ (uint64_t) a[0] | (uint64_t) a[1] << 32, (uint64_t) b[0] | (uint64_t) b[1] << 32, a[2] });
            if (a[3] == 0x10U) break;
        }
    }
    c.weight = weight_kind(c.moves[0].dst, c.moves[0].bytes) >= 0;
    for (const xfer_t & x : c.moves) {
        const uint8_t * src = is_ddr(x.src) ? ddr_bus(x.src, x.bytes) : vpu_bus(x.src, x.bytes);
        c.snap.emplace_back(src, src + x.bytes);
        if (ch == 2) {
            // channel 2 only copies SPU_OUT to one of the two early result slots
            assert(x.src == LMM_BASE_PHYS + SPU_OUT_BASE && x.bytes <= 0x1000U);
            assert(x.dst == DDR_BASE_PHYS + 0x341000U || x.dst == DDR_BASE_PHYS + 0x342000U);
            memset(ddr_bus(x.dst, x.bytes), 0xCD, x.bytes);
        }
        if (g_tracing) {
            char line[96];
            snprintf(line, sizeof(line), "D%d %llx %llx %x", ch, (unsigned long long) x.src, (unsigned long long) x.dst, x.bytes);
            g_trace.push_back(line);
        }
    }
    if (ch == 1) {  // a WEIGHT load starts (channel 1 goes first)
        const uint32_t slot = (uint32_t) ((c.moves[0].src - DDR_BASE_PHYS - WEIGHT_BASE) / P2_PIPELINE_WEIGHT_SLOT_BYTES);
        assert((vreg(REG_BANK) & 1U) == (slot & 1U));  // bank of the tile being loaded
        g_prefetch_load = g_bank_event == 2;           // H1: REG_BANK written and read back
        if (g_prefetch_load) {
            ++g_prefetch_loads;
            if (g_early_on) g_no_pl_write = true;      // H6 window opens
        }
        g_prev_poll_busy = false;
        g_count_reads = true;
        g_load_reads = 0;
    }
    ++g_ch_starts[ch];
    c.busy = true;
    c.deadline = g_ns + g_ch_ns[ch];
}
static int reg_channel(const volatile Reg * p) {
    const volatile char * a = reinterpret_cast<const volatile char *>(p);
    for (int ch = 0; ch < 3; ++ch) {
        const char * r = reinterpret_cast<const char *>(&chan_regs(ch));
        if (a >= r && a < r + sizeof(dma_ctrl)) return ch;
    }
    return -1;
}
Reg::operator uint32_t() const volatile {
    if (reg_channel(this) >= 0) advance();
    return v;
}
void Reg::operator=(uint32_t value) volatile {
    const int ch = reg_channel(this);
    assert(ch >= 0);
    dma_ctrl & r = chan_regs(ch);
    if (this == &r.ZDMA_CH_ISR || this == &r.ZDMA_CH_TOTAL_BYTE) { v = v & ~value; return; }
    assert(r.ZDMA_CH_CTRL2.v == 0U);  // no register may change while the channel owns them
    v = value;
    if (this == &r.ZDMA_CH_CTRL2 && value == 1U) ch_start(ch);
}

static void trace_reg(char op, uint32_t off, uint32_t val) {
    if (!g_tracing) return;
    char line[48];
    snprintf(line, sizeof(line), "%c %x %x", op, off, val);
    g_trace.push_back(line);
}
static inline uint32_t vpu_rd32(uint32_t off) {
    advance();
    uint32_t v = vreg(off);
    if (off == REG_STATUS) {
        v = g_ip.running ? STATUS_BUSY : g_ip.done ? STATUS_DONE : 0U;
        if (weight_load_busy()) {  // reads made by the channel-0 hook
            assert(g_ns / 1000 - g_ip.launch_ns / 1000 >= g_believed_us);
            assert(!g_prev_poll_busy || g_ns - g_prev_poll_ns >= 1000);
            g_prev_poll_busy = (v & STATUS_DONE) == 0U;
            g_prev_poll_ns = g_ns;
            if (g_prev_poll_busy) ++g_busy_polls;
        }
    } else if (off == REG_BANK_STAT) {
        v = (vreg(REG_BANK) & 3U) | ((uint32_t) g_ip.done_bank << 9);
    } else if (off == REG_DONE_JOB) {
        v = g_ip.done_job;
    } else if (off == REG_ACTIVE_JOB) {
        v = g_ip.running ? g_ip.job : 0U;
    } else if (off == REG_SPU_STREAM_STATUS) {
        v = g_ip.running ? 0U : SPU_STREAM_STATUS_QUIESCENT;
    } else if (off == REG_P3_STREAM_STATUS) {
        v = P3_STATUS_SPLIT_ENABLE | (g_ip.running ? P3_STATUS_LOCK_VALID : 0U);
    } else if (off == REG_BANK) {
        if (g_bank_event == 1) g_bank_event = 2;
    }
    if (g_count_reads) {
        ++g_load_reads;
        if (off == REG_DUAL_COLLISIONS) {
            g_count_reads = false;
            if (g_prefetch_load) g_max_load_reads = std::max(g_max_load_reads, g_load_reads);
        }
    }
    trace_reg('R', off, v);
    return v;
}
static inline void vpu_wr32(uint32_t off, uint32_t val) {
    advance();
    trace_reg('W', off, val);
    assert(!g_no_pl_write);  // H6: no PL write from the load start until channel 2 has copied X
    if (weight_load_busy()) {
        assert(off != REG_BANK);                                    // H2
        assert(off != REG_COL_BEATS || val == vreg(REG_COL_BEATS));  // H2
    }
    if (off == REG_CTRL) {
        if (val == CTRL_CLEAR_DONE) { assert(!g_ip.running); g_ip.done = false; }
        else { assert(val == CTRL_START); ip_start(); }
        return;
    }
    if (off == REG_BANK) g_bank_event = 1;
    vreg(off) = val;
}

// ----- system calls of the channel-2 start-up path -----
static int  g_open_fds = 0, g_maps_live = 0, g_dma2_opens = 0;
static bool g_uio_found = true;
static int fake_open(const char * path, int flags) {
    assert(strcmp(path, "/dev/uio6") == 0 && flags == (O_RDWR | O_SYNC | O_CLOEXEC));
    ++g_dma2_opens; ++g_open_fds;
    return 106;
}
static int fake_close(int fd) { assert(fd == 106); --g_open_fds; return 0; }
static int fake_flock(int fd, int op) { assert(fd == 106 && op == (LOCK_EX | LOCK_NB)); return 0; }
static void * fake_mmap(void * addr, size_t len, int prot, int flags, int fd, off_t off) {
    assert(addr == nullptr && flags == MAP_SHARED && fd == 106 && off == 0);
    assert(len == (size_t) DMA_MMAP_SIZE && prot == (PROT_READ | PROT_WRITE));
    ++g_maps_live;
    return &g_regs2;
}
static int fake_munmap(void * p, size_t len) {
    assert(p == (void *) &g_regs2 && len == (size_t) DMA_MMAP_SIZE);
    --g_maps_live;
    return 0;
}
#define open   fake_open
#define close  fake_close
#define flock  fake_flock
#define mmap   fake_mmap
#define munmap fake_munmap
static bool find_uio_device_by_addr(uint64_t addr, const char * name, std::string * dev, size_t * bytes,
                                    std::string * resolved) {
    assert(addr == 0x00000000fd520000ULL && strcmp(name, "dma-controller") == 0);
    *dev = "/dev/uio6"; *bytes = (size_t) DMA_MMAP_SIZE; *resolved = name;
    return g_uio_found;
}
static bool uio_name_from_dev_path(const std::string & dev, std::string * uio) { assert(dev == "/dev/uio6"); *uio = "uio6"; return true; }
static bool parse_uio_map_offset(const std::string & uio, uint64_t * off) { assert(uio == "uio6"); *off = 0; return true; }
'''

STUBS = r'''
static fpga_token_timing_t g_token_timing = {};
static std::array<fpga_zdma_split_t, 5> g_zdma_split = {};
static bool fpga_p2_residency_job_still_valid(const fpga_tile_job_t &) { return true; }
static bool fpga_p2_dma_pipeline_slot_ranges(uint32_t, uint32_t, size_t, size_t) { return true; }
static void fpga_p2_residency_build_tensor(const struct ggml_tensor *, int64_t, int64_t) {}
static void fpga_log_prompt_weight_reuse(const char *, int64_t, long long, uint64_t) {}
static size_t fpga_p3_scratch_bytes(int) { return 16U; }
static bool fpga_p3_pack_scratch_words(const block_q8_0_t * act, int blocks, uint32_t * out, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (int b = 0; b < blocks; ++b) h = fnv(act[b].qs, sizeof(act[b].qs), h);
    for (size_t i = 0; i < n; ++i) out[i] = (uint32_t) (h >> (8U * i)) + (uint32_t) i;
    return true;
}
static void fpga_ip_timer_observe(fpga_tile_job_t & job, long long) { job.ip_compute_us = g_believed_us; }
'''

PIPELINE_STUBS = r'''
// Lookahead stubs: the job record and the real packer, without the helper threads.
static constexpr size_t SCALE_BYTES = 0x400U;
static uint32_t g_next_job = 1;
static void fill_job(fpga_tile_job_t & job, const struct ggml_tensor * src0, const block_q8_0_t * act, int64_t row0, int rows,
                     int64_t k0, int blocks, int64_t col, uint32_t tile_id, int bank, uint32_t weight_off, uint32_t scale_off) {
    job = {};
    job.bank = bank; job.job_id = g_next_job++; job.tile_id = tile_id; job.tensor_id = 5U;
    job.row0 = row0; job.rows = rows; job.k_block0 = k0; job.col = col;
    job.group_blocks = blocks; job.group_beats = blocks * VPU_BLOCK_BEATS;
    const size_t pairs = ((size_t) rows + 1U) / 2U;
    job.act_bytes = (size_t) job.group_beats * 16U;
    job.weight_bytes = pairs * (size_t) job.group_beats * 32U;
    job.scale_bytes = SCALE_BYTES;
    job.spu_result_bytes = (size_t) rows * 16U;
    job.weight_src_off = weight_off; job.scale_src_off = scale_off;
    job.act_group = act; job.src0 = src0;
    job.p3_split_scale = true; job.p3_act_group = act; job.scratch_bytes = 16U;
    size_t written = 0;
    const bool packed = fpga_pack_direct_weight_pair_range(reinterpret_cast<volatile uint32_t *>(g_ddr + weight_off), src0,
        src0->data, row0, k0, rows, blocks, job.group_beats, 0U, pairs, false, &written);
    assert(packed && written * 4U == job.weight_bytes);
    for (size_t i = 0; i < SCALE_BYTES; ++i) g_ddr[scale_off + i] = (uint8_t) ((size_t) row0 * 31U + (size_t) k0 * 7U + i);
}
static bool fpga_prepare_q8_tile_job(fpga_tile_job_t & job, const struct ggml_tensor * src0, const void *,
        const block_q8_0_t * act, int64_t row0, int rows, int64_t k0, int blocks, int64_t col, uint32_t tile_id, int bank,
        fpga_stage_totals_t *, fpga_prompt_weight_staging_t *, uint32_t weight_off, uint32_t scale_off) {
    fill_job(job, src0, act, row0, rows, k0, blocks, col, tile_id, bank, weight_off, scale_off);
    for (int i = 0; i < blocks * VPU_BLOCK_BEATS; ++i) {  // the production prepare also stages ACT at ACT_BASE
        ddr_write_i8x16(ACT_BASE + (uint32_t) i * 16U, act[i / VPU_BLOCK_BEATS].qs + (i % VPU_BLOCK_BEATS) * VPU_NUM_LANES);
    }
    return true;
}
static bool fpga_p2_dma_pipeline_geometry(size_t rows, size_t, int group_beats, size_t * weight_bytes, size_t * scale_bytes,
        size_t * pairs, size_t * words_per_pair, size_t * scale_entries, bool) {
    *pairs = (rows + 1U) / 2U; *weight_bytes = *pairs * (size_t) group_beats * 32U; *scale_bytes = SCALE_BYTES;
    *words_per_pair = (size_t) group_beats * 8U; *scale_entries = rows;
    return true;
}
static bool fpga_p2_dma_pipeline_admit(fpga_p2_dma_pipeline_lookahead_t & l, const struct ggml_tensor * src0, const void * data,
        const block_q8_0_t * act, int64_t row0, int rows, int64_t k0, int blocks, int64_t col, uint32_t tile_id, int bank,
        fpga_stage_totals_t * totals, uint32_t weight_off, uint32_t scale_off) {
    l = {};
    l.valid = true; l.totals = totals; l.source_epoch = g_p2_weight_residency_epoch; l.weight_data_base = data;
    fill_job(l.job, src0, act, row0, rows, k0, blocks, col, tile_id, bank, weight_off, scale_off);
    return true;
}
static bool fpga_p2_dma_pipeline_finalize(fpga_p2_dma_pipeline_lookahead_t &) { return true; }
static void fpga_p2_dma_pipeline_invalidate(fpga_p2_dma_pipeline_lookahead_t * l) { *l = {}; }
'''

CHECKS = r'''
static bool has(const char * text) { return g_log.find(text) != std::string::npos; }

static void reset(const char * env) {
#ifdef HAS_EARLY
    fpga_early_load_close();
#endif
    for (int ch = 0; ch < 3; ++ch) {
        memset((void *) &chan_regs(ch), 0, sizeof(dma_ctrl));
        chan_regs(ch).ZDMA_CH_CTRL0.v = 0x80U;
        g_ch[ch] = chan_t();
        g_ch_starts[ch] = 0;
    }
    g_ch_ns[0] = 20000; g_ch_ns[1] = 18000; g_ch_ns[2] = 2000;
    for (size_t i = 0; i < g_ddr_map_size; ++i) g_ddr[i] = (uint8_t) ((i * 2654435761U) >> 23);
    memset(g_vpu, 0, g_vpu_map_size);
    for (auto & m : g_mat) std::fill(m.begin(), m.end(), (uint8_t) 0xEE);
    memset(g_act, 0xEE, sizeof(g_act));
    g_ip = ip_t(); g_ip_ns = 0; g_believed_us = 0; g_starts_log.clear();
    g_bank_event = 0; g_early_on = g_prefetch_load = g_no_pl_write = g_count_reads = g_prev_poll_busy = false;
    g_prefetch_loads = g_load_reads = g_max_load_reads = g_busy_polls = 0;
    g_ch2_fault = 0; g_inject_reject = g_corrupt_bank_pre = g_corrupt_bank_post = g_faulted = false;
    g_starts_at_fault = 0;
    g_log.clear(); g_trace.clear(); g_tracing = false;
    g_token_timing = {}; g_token_timing.active = true; g_zdma_split = {};
    g_zdma_chain_enabled = g_zdma_chain_scale = true;
    g_vpu_pingpong_supported = g_vpu_descriptor_supported = true;
    g_dual_weight_enabled = true; g_dma1 = &g_regs1; fpga_q8_pack_set_split_pairs(true);
    for (int i = 0; i < 4; ++i) g_dual_hw_base[i] = vreg(REG_DUAL_P1_EVEN_BEATS + 4U * i);
    g_p2_weight_prefetch_skip_geometry = 0;
    g_p2_act_bank_reused_jobs = 0;
    g_p3_matmul_active = true;
    g_next_job = 1;
    g_uio_found = true; g_dma2_opens = 0;
    if (env) setenv("FPGA_EARLY_LOAD", env, 1); else unsetenv("FPGA_EARLY_LOAD");
    g_ns = 1000000;
}
static void init() {
#ifdef HAS_EARLY
    fpga_early_load_init();
    g_early_on = g_early_load_enabled;
    for (int & s : g_ch_starts) s = 0;
    g_zdma_split = {}; g_token_timing = {}; g_token_timing.active = true;
#endif
    g_ns = 1000000;
}

struct run_t {
    bool ok;
    std::vector<float> out, want;
};
// One decode matmul (m = 1) through the production tile loop, and the same sums computed from the source data.
static run_t matmul(int n, int nb, int max_rows, int max_blocks, uint32_t seed) {
    g_vpu_max_rows = max_rows;
    g_packed_q8_max_blocks = max_blocks;
    static std::vector<block_q8_0> weights;
    static std::vector<block_q8_0_t> acts;
    weights.assign((size_t) n * (size_t) nb, block_q8_0());
    acts.assign((size_t) nb, block_q8_0_t());
    uint32_t x = seed * 2654435761U + 1U;
    const auto next = [&x]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (int8_t) (x >> 11); };
    for (auto & b : weights) for (auto & q : b.qs) q = next();
    for (auto & b : acts) for (auto & q : b.qs) q = next();
    ggml_tensor src0 = {}, dst = {};
    src0.data = weights.data(); src0.nb[1] = (size_t) nb * sizeof(block_q8_0); snprintf(src0.name, sizeof(src0.name), "w");
    run_t r = { false, std::vector<float>((size_t) n, -1.0f), std::vector<float>((size_t) n, 0.0f) };
    dst.data = r.out.data(); dst.nb[0] = sizeof(float); dst.nb[1] = (size_t) n * sizeof(float);
    std::vector<float> accum;
    fpga_stage_totals_t totals = {};
#ifdef HAS_EARLY
    r.ok = fpga_hw_q8_0_matmul_dma_to_ip_pipelined(&src0, &dst, acts, &totals, "w", 0, nb * 32, n, 1, nb, accum);
#else  // 7e1d2db still takes the unused activation scales
    r.ok = fpga_hw_q8_0_matmul_dma_to_ip_pipelined(&src0, &dst, acts, {}, &totals, "w", 0, nb * 32, n, 1, nb, accum);
#endif
    for (int row0 = 0; row0 < n; row0 += max_rows) {
        const int rows = std::min(max_rows, n - row0);
        for (int k0 = 0; k0 < nb;) {
            const int blocks = packed_q8_group_blocks_for_rows(rows, nb - k0);
            std::vector<uint8_t> act, scale(64), w;
            for (int b = 0; b < blocks; ++b) act.insert(act.end(), (uint8_t *) acts[(size_t) (k0 + b)].qs, (uint8_t *) acts[(size_t) (k0 + b)].qs + 32);
            for (size_t i = 0; i < scale.size(); ++i) scale[i] = (uint8_t) ((size_t) row0 * 31U + (size_t) k0 * 7U + i);
            uint32_t scratch[4];
            fpga_p3_pack_scratch_words(&acts[(size_t) k0], blocks, scratch, 4);
            for (int row = 0; row < rows; ++row) {
                w.clear();
                for (int b = 0; b < blocks; ++b) {
                    const block_q8_0 & q = weights[(size_t) (row0 + row) * (size_t) nb + (size_t) (k0 + b)];
                    w.insert(w.end(), (const uint8_t *) q.qs, (const uint8_t *) q.qs + 32);
                }
                const int64_t q16 = q16_of(w.data(), act.data(), w.size(), scale.data(), scratch);
                r.want[(size_t) (row0 + row)] += (float) q16 * (1.0f / 65536.0f);
            }
            k0 += blocks;
        }
    }
    return r;
}
static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
static void expect_idle() {
    for (int ch = 0; ch < 3; ++ch) assert(!g_ch[ch].busy && chan_regs(ch).ZDMA_CH_CTRL2.v == 0U);
    assert(!g_ip.running);
}
static void expect_good(const run_t & r, int tiles) {
    assert(r.ok && !has("[ERROR]"));
    assert(same_bits(r.out, r.want));
    expect_idle();
    assert((int) g_starts_log.size() == tiles);
    for (int i = 0; i < tiles; ++i) assert(g_starts_log[(size_t) i].job == (uint32_t) i + 1U && g_starts_log[(size_t) i].bank == (i & 1));
}

#ifdef HAS_EARLY
static void expect_stats(int early, int first, int geometry) {
    const fpga_early_stats_t & s = g_early_total;
    assert(s.early == early && s.first == first && s.geometry == geometry && s.other == 0);
    assert(g_prefetch_loads == early && g_ch_starts[2] == early);
    if (early > 0) assert(s.copy_us > 0);  // load_to_start can round to 0 us on the emulated clock
}

static int case_tiles_reused_act() {
    int max_reads = 0;
    for (int tiles : { 1, 2, 3, 4, 27 }) {
        reset(nullptr); init();
        assert(g_early_load_enabled && has("[EARLY_LOAD_INIT] enabled=1 reason=ok"));
        const run_t r = matmul(tiles * 8, 4, 8, 54, (uint32_t) tiles);
        expect_good(r, tiles);
        expect_stats(tiles - 1, 1, 0);
        assert(g_early_total.late == 0 && g_early_total.act_early == (tiles > 1 ? 1 : 0));
        assert(g_zdma_split[3].desc == tiles);  // tiles - 1 copies on channel 2, the last tile by the old drain
        assert(g_max_load_reads <= 80);
        max_reads = std::max(max_reads, g_max_load_reads);
    }
    return max_reads;
}

static void case_new_act_every_tile() {
    reset(nullptr); init();
    const run_t r = matmul(512, 216, 256, 54, 11U);  // 2 row tiles x 4 groups of 54 blocks
    expect_good(r, 8);
    expect_stats(7, 1, 0);
    assert(g_early_total.act_early == 7);
    assert(g_p2_act_bank_reused_jobs == 0U);
}

static void case_same_bits_as_old_order() {
    static const int shapes[][4] = { { 37, 7, 8, 3 }, { 50, 10, 16, 54 }, { 300, 60, 256, 54 }, { 23, 4, 5, 54 } };
    for (const auto & s : shapes) for (uint32_t seed = 1; seed <= 3; ++seed) {
        reset("0"); init();
        const run_t old_order = matmul(s[0], s[1], s[2], s[3], seed);
        assert(old_order.ok && g_early_total.early == 0 && g_ch_starts[2] == 0);
        reset(nullptr); init();
        g_ip_ns = 3000 * (long long) seed;
        const run_t early = matmul(s[0], s[1], s[2], s[3], seed);
        assert(early.ok && !has("[ERROR]"));
        assert(same_bits(early.out, old_order.out) && same_bits(early.out, early.want));
    }
}

static void case_different_col_beats() {
    reset(nullptr); init();
    const run_t r = matmul(24, 7, 8, 3, 5U);  // groups of 3, 2, 2 blocks in each of 3 row tiles
    expect_good(r, 9);
    expect_stats(3, 1, 5);
    assert(g_p2_weight_prefetch_skip_geometry == 5);
}

static void case_timing() {
    struct timing_t { long long ip_ns, ch2_ns, believed_us; int late; };
    static const timing_t timings[] = {
        { 0, 2000, 0, 0 },        { 10000, 2000, 10, 0 },   { 10000, 2000, 0, 0 },
        { 60000, 2000, 60, 4 },   { 60000, 2000, 0, 4 },    { 0, 60000, 0, 4 },  { 10000, 60000, 0, 4 },
    };
    for (const timing_t & t : timings) {
        reset(nullptr); init();
        g_ip_ns = t.ip_ns; g_ch_ns[2] = t.ch2_ns; g_believed_us = t.believed_us;
        const run_t r = matmul(40, 4, 8, 54, 21U);
        expect_good(r, 5);
        expect_stats(4, 1, 0);
        assert(g_early_total.late == t.late);
        assert((g_early_total.late_us > 0) == (t.late > 0));
        if (t.late > 0) assert(g_early_total.load_to_start_us > 0);  // includes the wait for X after the load
        if (t.ip_ns == 60000 && t.believed_us == 0) assert(g_busy_polls >= 10);  // the 1 us cadence was exercised
        if (t.believed_us > 0 && t.ip_ns == 60000) assert(g_busy_polls == 0);
    }
}

static void case_faults() {
    struct fault_t { const char * name; const char * log; };
    static const fault_t faults[] = {
        { "ch2_error", "ZDMA ch2 error" }, { "ch2_hang", "ZDMA ch2 completion timeout" },
        { "ch2_short", "ZDMA ch2 byte count mismatch" }, { "ch2_stuck", "" },
        { "reject", "DUAL_WEIGHT_HW_REJECT" }, { "bank_pre", "REG_BANK readback mismatch phase=pre" },
        { "bank_post", "REG_BANK readback mismatch phase=post" },
    };
    for (const fault_t & f : faults) for (int slow = 0; slow < 2; ++slow) {
        reset(nullptr); init();
        g_ip_ns = slow ? 60000 : 0;  // the fault hits inside the load (hook) or in the late path
        const std::string name = f.name;
        g_ch2_fault = name == "ch2_error" ? 1 : name == "ch2_hang" ? 2 : name == "ch2_stuck" ? 3 : name == "ch2_short" ? 4 : 0;
        g_inject_reject = name == "reject";
        g_corrupt_bank_pre = name == "bank_pre";
        g_corrupt_bank_post = name == "bank_post";
        bool fatal = false, ok = false;
        try {
            ok = matmul(40, 4, 8, 54, 31U).ok;
        } catch (const std::runtime_error & e) {
            fatal = strstr(e.what(), "ZDMA channel 2 EN remained set") != nullptr;
            assert(fatal);
        }
        assert(g_faulted && !ok);
        assert(fatal == (name == "ch2_stuck"));
        assert((int) g_starts_log.size() == g_starts_at_fault);  // no START after the fault
        if (!fatal) {
            assert(has("[ERROR]") && has(f.log));
            for (int ch = 0; ch < 3; ++ch) assert(chan_regs(ch).ZDMA_CH_CTRL2.v == 0U && !g_ch[ch].busy);
        }
        g_regs2.ZDMA_CH_CTRL2.v = 0U;
    }
}

static void case_init() {
    const auto disabled = [](const char * reason) {
        assert(!g_early_load_enabled && g_dma2 == nullptr && g_dma2_fd == -1 && g_open_fds == 0 && g_maps_live == 0);
        assert(has((std::string("[EARLY_LOAD_INIT] enabled=0 reason=") + reason + "\n").c_str()));
    };
    const auto old_order_runs = [&](const char * reason) {
        disabled(reason);
        const run_t r = matmul(40, 4, 8, 54, 41U);
        assert(r.ok && same_bits(r.out, r.want));
        assert(g_early_total.early == 0 && g_early_total.first == 1 && g_early_total.other == 4 && g_ch_starts[2] == 0);
        assert(g_early_total.load_to_start_us > 0 && g_early_total.gap_us > 0);  // measured in both orders
    };
    for (const char * env : { "", "1" }) {
        reset(env); init();
        assert(g_early_load_enabled && g_dma2 == &g_regs2 && g_open_fds == 1 && g_maps_live == 1 && !has("[ERROR]"));
        fpga_early_load_close();
        assert(!g_early_load_enabled && g_dma2 == nullptr && g_open_fds == 0 && g_maps_live == 0);
    }
    reset("2");
    bool fatal = false;
    try { init(); } catch (const std::runtime_error & e) { fatal = strstr(e.what(), "FPGA_EARLY_LOAD") != nullptr; }
    assert(fatal && g_dma2_opens == 0);

    reset("0"); init(); assert(g_dma2_opens == 0); old_order_runs("disabled_by_env");
    reset(nullptr); g_uio_found = false; init(); assert(g_dma2_opens == 0); old_order_runs("dma2_uio_not_found");
    reset(nullptr); g_ch2_fault = 5; init(); g_ch2_fault = 0; old_order_runs("selftest_mismatch");
    reset(nullptr); g_ch2_fault = 1; init(); g_ch2_fault = 0; g_faulted = false; old_order_runs("selftest_transfer");
    reset(nullptr); g_regs2.ZDMA_CH_CTRL2.v = 1U; init(); disabled("dma2_already_enabled"); g_regs2.ZDMA_CH_CTRL2.v = 0U;
    reset(nullptr); g_dual_weight_enabled = false; init(); disabled("dual_weight_off"); assert(g_dma2_opens == 0);
    reset(nullptr); g_zdma_chain_scale = false; init(); disabled("scale_chain_off"); assert(g_dma2_opens == 0);
    reset(nullptr); g_vpu_pingpong_supported = false; init(); disabled("vpu_feature_missing"); assert(g_dma2_opens == 0);
}
#endif

// Same scenarios for this source with FPGA_EARLY_LOAD=0 and for 7e1d2db: print every register and DMA access.
static void print_trace() {
    static const int shapes[][5] = {  // n, nb, max_rows, max_blocks, ip_ns
        { 24, 4, 8, 54, 0 }, { 40, 7, 8, 3, 5000 }, { 37, 4, 8, 54, 60000 }, { 300, 60, 256, 54, 30000 },
    };
    for (const auto & s : shapes) {
        reset("0"); init();
        g_ip_ns = s[4];
        g_tracing = true;
        const run_t r = matmul(s[0], s[1], s[2], s[3], 51U);
        g_tracing = false;
        assert(r.ok && same_bits(r.out, r.want));
        assert(g_dma2_opens == 0 && g_ch_starts[2] == 0);
        for (const std::string & line : g_trace) puts(line.c_str());
        for (float v : r.out) { uint32_t bits; memcpy(&bits, &v, 4); printf("O %08x\n", bits); }
        assert(!g_trace.empty());
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "trace") == 0) {
        print_trace();
        return 0;
    }
#ifdef HAS_EARLY
    const int max_reads = case_tiles_reused_act();
    puts("case 1 ok: 1/2/3/4/27 tiles, ACT reused");
    case_new_act_every_tile();
    puts("case 2 ok: a new ACT for every tile");
    case_same_bits_as_old_order();
    puts("case 3 ok: random data, same bits as the old order");
    case_different_col_beats();
    puts("case 4 ok: different COL_BEATS take the old order");
    case_timing();
    puts("case 5 ok: X done before/during/after the load, slow channel 2, unknown compute time");
    case_faults();
    puts("case 6 ok: channel-2 error/hang/short/stuck, port-2 reject, REG_BANK readback");
    case_init();
    puts("case 8 ok: environment, missing uio6, self-test failures, missing features");
    printf("max PL register reads in one early load (X done at the first REG_STATUS read): %d\n", max_reads);
#endif
    return 0;
}
'''


def harness(source, early):
    constants = between("#define REG_BASE_PHYS", "static constexpr size_t  FPGA_P2_PACK_PARALLEL_MIN_BYTES", source)
    constants += between("static constexpr int P2_HOOK_READ_ROWS", "\n", source) + "\n"
    assert constants.count("typedef uint32_t U32;") == 1
    constants = constants.replace("typedef uint32_t U32;", "typedef Reg U32;")
    types = definition("enum fpga_slot_state_t", source) + ";\n"
    types += "".join(typedef(n, source) for n in ("fpga_stage_totals_t", "fpga_tile_job_t",
                                                  "fpga_p2_dma_pipeline_lookahead_t", "fpga_token_timing_t",
                                                  "zdma_completion_info_t"))
    types += between("typedef bool (*fpga_dma_poll_hook_fn)", "} fpga_dma_poll_hook_t;", source) + "} fpga_dma_poll_hook_t;\n"
    for name in ("struct fpga_zdma_split_t", "struct fpga_dma_seg_t", "struct fpga_p2_descriptor_words_t",
                 "struct fpga_prompt_weight_staging_t"):
        types += definition(name, source) + ";\n"
    types += typedef("fpga_p2_prefetch_read_ctx_t", source)
    if early:
        types += definition("struct fpga_early_stats_t", source) + ";\n"
        types += "static fpga_early_stats_t g_early_graph = {};\nstatic fpga_early_stats_t g_early_total = {};\n"
    counters = between("static long long g_p2_weight_prefetch_jobs", "static long long g_p3_graph_mode_switches_start",
                       source)

    def take(*signatures):
        return "\n".join(definition(s, source) for s in signatures) + "\n"

    functions = take("static bool range_fits(", "static bool ddr_range_fits(", "static uint8_t * ddr_ptr(",
                     "static volatile uint32_t * ddr_checked_u32_ptr(", "static inline uint32_t ddr_pack_i8x4_le(",
                     "static inline void ddr_store_i8x16_words(")
    functions += "static void fpga_ddr_staging_readback_commit(uint32_t off, size_t bytes);\n"
    functions += take("static void ddr_write_i8x16(", "static bool fpga_p2_ddr_sync(", "static bool phys_to_ddr_offset(",
                      "static bool phys_range_fits(", "static void fpga_ddr_staging_readback_commit(uint32_t off, size_t bytes) {",
                      "static void zdma_set_addr(", "static uint32_t zdma_total_byte_clear(",
                      "static bool zdma_wait_channel_disabled(", "static bool zdma_clear_isr_for_new_transfer(",
                      "static bool zdma_wait_transfer_complete(", "static bool fpga_dma_copy_one(")
    functions += "static bool fpga_dma_copy(uint64_t, uint64_t, size_t, const char *, const fpga_dma_poll_hook_t * = nullptr);\n"
    functions += take("static bool fpga_dma_write_to_ip(", "static bool fpga_dma_read_from_ip(", "static bool fpga_dma_copy(",
                      "static void zdma_write_linear_dscr(", "static bool fpga_dma_chain(")
    functions += between("// ZDMA channel 1: bandwidth probe and the dual weight port.",
                         "static const char * fpga_bw_open_dma1(", source)
    functions += take("static void fpga_bw_init_dma1(", "static bool fpga_bw_launch(", "static bool fpga_dma1_wait(",
                      "static void fpga_dual_weight_split_bytes(", "static bool fpga_dual_weight_transfer(",
                      "static uint32_t fpga_slot_state_word(", "static void vpu_select_banks(",
                      "static void vpu_write_tile_descriptor(", "static bool fpga_write_post_spu_descriptor(",
                      "static bool fpga_commit_p2_dma_filling_descriptor(", "static bool vpu_verify_done_job(",
                      "static void configure_vpu(", "static bool wait_vpu_done(", "static bool wait_spu_stream_quiescent(",
                      "static bool wait_spu_stream_outputs(", "static uint32_t fpga_dma_chain_test_word(",
                      "static int packed_q8_group_blocks_for_rows(")
    functions += PIPELINE_STUBS
    functions += take("static bool fpga_p2_dma_pipeline_prepare_activation(", "static bool fpga_p2_dma_pipeline_consume(",
                      "struct fpga_p2_dma_pipeline_scope_guard") + ";\n"
    functions += take("static int64_t ddr_read_spu_q16_row(", "static bool fpga_submit_q8_tile_job(",
                      "static bool fpga_wait_and_drain_q8_tile_job(", "static bool fpga_release_pl_scaled_q8_tile_job(",
                      "static bool fpga_p2_result_read_check(", "static inline int64_t fpga_p2_result_decode_row(",
                      "static inline bool fpga_p2_result_accumulate_row(", "static bool fpga_p2_result_read_rows(",
                      "static bool fpga_p2_result_read_publish(", "static bool fpga_accumulate_pl_scaled_q8_tile_job(",
                      "static bool fpga_p2_prefetch_host_step(", "static bool fpga_p2_prefetch_read_poll_chunked(",
                      "static bool fpga_p2_prefetch_read_finish(", "static bool fpga_p2_weight_prefetch_promote(",
                      "static bool fpga_p2_weight_prefetch_dma(")
    if early:
        block = between(EARLY_BEGIN, EARLY_END, source)
        for phase in ("pre", "post"):  # fault injection at exactly these two readbacks
            read = "const uint32_t rb_%s = vpu_rd32(REG_BANK);" % phase
            assert block.count(read) == 1, read
            block = block.replace(read, "const uint32_t rb_%s = vpu_rd32(REG_BANK) ^ bank_fault(g_corrupt_bank_%s);" %
                                  (phase, phase))
        functions += block
    functions += take("static void store_dst_value(", "static inline void p2_cycle_mark(",
                      "static bool fpga_hw_q8_0_matmul_dma_to_ip_pipelined(")
    return "\n".join([PRELUDE, constants, STATE, types, STUBS, counters, functions, CHECKS])


with tempfile.TemporaryDirectory(prefix="fpga-early-load-") as tmp:
    tmp = Path(tmp)
    cxx = os.environ.get("CXX", "g++")
    inc = ["-I" + str(ROOT / "ggml/include"), "-I" + str(ROOT / "ggml/src"), "-I" + str(ROOT / "ggml/src/ggml-cpu")]
    warn = ["-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-Wno-unused-const-variable", "-Wno-unused-variable",
            "-Wno-unused-parameter"]
    (tmp / "new.cpp").write_text(harness(SOURCE, True), encoding="utf-8")
    (tmp / "base.cpp").write_text(harness(BASE, False), encoding="utf-8")

    def build(name, unit, flags, defines):
        obj = tmp / ("pack-" + name + ".o")
        exe = tmp / name
        subprocess.run([cxx, "-std=c++17", "-O1", "-g", *flags, *inc, "-c", str(ROOT / "ggml/src/ggml-cpu/fpga_q8_pack.cpp"),
                        "-o", str(obj)], check=True)
        subprocess.run([cxx, "-std=c++17", "-O1", "-g", *warn, *flags, *defines, *inc, str(tmp / unit), str(obj),
                        "-o", str(exe)], check=True)
        return exe

    new = build("new", "new.cpp", [], ["-DHAS_EARLY"])
    base = build("base", "base.cpp", [], [])
    subprocess.run([str(new)], check=True)
    new_trace = subprocess.run([str(new), "trace"], check=True, capture_output=True).stdout
    base_trace = subprocess.run([str(base), "trace"], check=True, capture_output=True).stdout
    assert new_trace.count(b"\n") > 1000
    assert new_trace == base_trace, "FPGA_EARLY_LOAD=0 differs from 7e1d2db"
    print("case 7 ok: FPGA_EARLY_LOAD=0 matches 7e1d2db,", new_trace.count(b"\n"), "trace lines")
    asan = build("asan", "new.cpp", ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"], ["-DHAS_EARLY"])
    subprocess.run([str(asan)], check=True, stdout=subprocess.DEVNULL)
    print("ran asan")
    print("PASS test-fpga-early-load (8 cases)")
