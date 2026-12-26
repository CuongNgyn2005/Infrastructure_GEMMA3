#!/usr/bin/env python3
"""TASK R early load: runs the production tile loop, early-load block, submit, drain and result reads against
emulated ZDMA channels 0/1/2 and an IP that computes every row from the WEIGHT, ACT, PARAM and scratch bytes it
holds. With FPGA_EARLY_LOAD=0 the register and DMA trace is compared access by access with 7e1d2db. Chains of
matmuls with resident tiles check the preload of the next matmul's first tile (FPGA_NEXT_LOAD). Held matmuls take
their activation from the Q8 copy the SPU left in the PL (VPU MODE bit 5)."""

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
assert '"FPGA_NEXT_LOAD"' in definition("static void fpga_report_ignored_env()", SOURCE)
NODE_LOOP = (ROOT / "ggml/src/ggml-cpu/ggml-cpu.c").read_text(encoding="utf-8")
assert ("if (state->ith == 0 && node->op == GGML_OP_MUL_MAT) {\n"
        "            fpga_hint_next_matmul(cgraph, node_n);") in NODE_LOOP, "thread 0 hints before each MUL_MAT"
assert 'fpga_early_log("EARLY_LOAD"' in definition("static bool fpga_token_timing_emit(int next_graph_seq,", SOURCE)
assert "g_early_graph = {};" in definition("static void fpga_token_timing_reset(void)", SOURCE)
matmul = definition("static bool fpga_hw_q8_0_matmul_dma_to_ip(const struct ggml_tensor * src0,", SOURCE)
assert "if (g_act_held) {" in matmul and matmul.index("if (g_act_held) {") < \
    matmul.index("} else if (!ensure_quantized_activation_matrix("), "a held activation is not quantized on the CPU"
assert "gb < group_blocks && !g_act_held;" in definition("static bool fpga_prepare_q8_tile_job(fpga_tile_job_t &", SOURCE)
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
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"  // the real ggml_cgraph, before the system calls are replaced below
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
static std::vector<block_q8_0_t> g_held;          // the result the SPU keeps as Q8; MODE bit 5 reads it
static int g_act_loads = 0, g_scratch_words = 0;  // DMA moves into ACT, register writes into SCRATCH
static bool fpga_p3_pack_scratch_words(const block_q8_0_t *, int, uint32_t *, size_t);
static std::vector<std::string> g_trace;
static bool g_tracing = false;

struct xfer_t { uint64_t src, dst; uint32_t bytes; };
static constexpr uint32_t RES_DDR_OFF = 0x400000U;  // resident tiles of the emulation: from here to the end of DDR
static std::vector<xfer_t> g_moves;                 // DMA moves since g_log_moves was set
static bool g_log_moves = false;
// The end of a hooked WEIGHT load, and the START that follows it.
static long long g_load_done_ns = -1, g_max_start_delay_ns = 0, g_late_at_load = 0;
static bool g_post_read = true;       // REG_BANK was read back after that load
static int  g_timed_starts = 0;       // early STARTs of loads X finished in
static std::string g_next_fault;      // armed when the load of the next matmul's first tile starts
static bool g_corrupt_col_beats = false;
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
    uint32_t rows = 0, cb = 0, job = 0, done_job = 0, k_block0 = 0;
    int bank = 0, done_bank = 0;
    bool held = false;
};
static ip_t      g_ip;
static long long g_ip_ns = 0;        // compute time of the IP
static long long g_believed_us = 0;  // ip_compute_us the host believes
struct start_t { uint32_t job; int bank; uint32_t mode; };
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
        ++g_act_loads;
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
    const uint8_t * act = g_act[g_ip.bank];
    std::vector<uint8_t> held;
    uint32_t held_scratch[4];
    if (g_ip.held) {  // values and scales of the held copy, from K_BLOCK0 on
        const uint32_t blocks = g_ip.cb / VPU_BLOCK_BEATS;
        assert(g_ip.k_block0 + blocks <= g_held.size());
        for (uint32_t b = 0; b < blocks; ++b) {
            const block_q8_0_t & q = g_held[g_ip.k_block0 + b];
            held.insert(held.end(), (const uint8_t *) q.qs, (const uint8_t *) q.qs + 32);
        }
        fpga_p3_pack_scratch_words(&g_held[g_ip.k_block0], (int) blocks, held_scratch, 4);
        act = held.data();
        scratch = reinterpret_cast<const uint8_t *>(held_scratch);
    }
    for (uint32_t r = 0; r < g_ip.rows; ++r) {
        const int64_t q16 = q16_of(&g_mat[g_ip.bank][(size_t) r * MAT_BEATS * 16U], act, bytes, scale, scratch);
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
    const uint32_t mode = vreg(REG_MODE);
    assert(mode == 0x11U || mode == 0x31U);
    g_ip.held = mode == 0x31U;
    g_ip.k_block0 = vreg(REG_K_BLOCK0);
    g_ip.running = true;
    g_ip.launch_ns = g_ns;
    g_ip.deadline = g_ns + g_ip_ns;
    g_starts_log.push_back({ g_ip.job, g_ip.bank, mode });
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
    if (c.weight && g_prefetch_load && !weight_load_busy()) g_load_done_ns = g_ns;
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
        if (g_log_moves) g_moves.push_back(x);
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
        const uint64_t off = c.moves[0].src - DDR_BASE_PHYS;
        const bool hooked = g_bank_event == 2;         // H1: REG_BANK written and read back
        if (off >= RES_DDR_OFF) {  // resident source: a hooked load fills the bank the IP was not started in last
            if (hooked) assert((vreg(REG_BANK) & 1U) == (uint32_t) (1 - g_ip.bank));
        } else {
            const uint32_t slot = (uint32_t) ((off - WEIGHT_BASE) / P2_PIPELINE_WEIGHT_SLOT_BYTES);
            assert((vreg(REG_BANK) & 1U) == (slot & 1U));  // bank of the tile being loaded
        }
        g_prefetch_load = hooked;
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
    } else if (off == REG_COL_BEATS && g_corrupt_col_beats) {
        g_corrupt_col_beats = false;
        fault_now();
        v ^= 1U;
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
    if (off >= SPU_SCRATCH_BASE && off < SPU_SCRATCH_BASE + 2U * P3_BANK_BYTES) ++g_scratch_words;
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
// Fake residency: the tiles a test registers.
static std::array<fpga_p2_resident_tile_t, 128> g_p2_resident_tiles = {};
static size_t   g_res_count = 0;
static uint32_t g_res_next_off = RES_DDR_OFF;
static bool     g_p2_weight_residency_enabled = true;
static const struct ggml_tensor * g_res_bad = nullptr;  // lookups of this tensor report broken metadata
static uint32_t fpga_p2_residency_lookup(const struct ggml_tensor * src0, int64_t row0, int rows, int64_t k0, int blocks,
                                         int beats) {
    if (src0 == g_res_bad) return P2_WEIGHT_RESIDENCY_INVALID_SLOT;
    for (size_t i = 0; i < g_res_count; ++i) {
        const fpga_p2_resident_tile_t & t = g_p2_resident_tiles[i];
        if (t.tensor == src0 && t.row0 == row0 && t.rows == rows && t.k_block0 == k0 && t.group_blocks == blocks &&
            t.group_beats == beats) {
            return (uint32_t) i;
        }
    }
    return P2_WEIGHT_RESIDENCY_NO_SLOT;
}
static bool fpga_p2_residency_job_still_valid(const fpga_tile_job_t & job) {
    if (!job.p2_residency_hit) return true;
    if (job.p2_residency_slot >= g_res_count) return false;
    const fpga_p2_resident_tile_t & t = g_p2_resident_tiles[job.p2_residency_slot];
    return job.weight_src_off == t.qs_off && job.p2_residency_epoch == t.epoch && job.p2_residency_seal == t.seal;
}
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
// Packed WEIGHT and the SCALE bytes of one tile; op_params[0] tells the tensors' scales apart.
static void pack_tile(const struct ggml_tensor * src0, int64_t row0, int rows, int64_t k0, int blocks, uint32_t weight_off,
                      uint32_t scale_off) {
    const size_t pairs = ((size_t) rows + 1U) / 2U;
    const int    beats = blocks * VPU_BLOCK_BEATS;
    size_t written = 0;
    const bool packed = fpga_pack_direct_weight_pair_range(reinterpret_cast<volatile uint32_t *>(g_ddr + weight_off), src0,
        src0->data, row0, k0, rows, blocks, beats, 0U, pairs, false, &written);
    assert(packed && written * 4U == pairs * (size_t) beats * 32U);
    for (size_t i = 0; i < SCALE_BYTES; ++i) {
        g_ddr[scale_off + i] = (uint8_t) ((size_t) row0 * 31U + (size_t) k0 * 7U + i + (size_t) src0->op_params[0]);
    }
}
static bool fill_job(fpga_tile_job_t & job, const struct ggml_tensor * src0, const block_q8_0_t * act, int64_t row0, int rows,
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
    const uint32_t slot = g_p2_weight_residency_enabled ?
        fpga_p2_residency_lookup(src0, row0, rows, k0, blocks, job.group_beats) : P2_WEIGHT_RESIDENCY_NO_SLOT;
    if (slot == P2_WEIGHT_RESIDENCY_INVALID_SLOT) return false;
    if (slot != P2_WEIGHT_RESIDENCY_NO_SLOT) {  // packed at registration
        const fpga_p2_resident_tile_t & t = g_p2_resident_tiles[slot];
        job.weight_src_off = t.qs_off; job.scale_src_off = t.scale_off;
        job.p2_residency_hit = true; job.p2_residency_slot = slot;
        job.p2_residency_epoch = t.epoch; job.p2_residency_seal = t.seal;
        return true;
    }
    pack_tile(src0, row0, rows, k0, blocks, weight_off, scale_off);
    return true;
}
static bool fpga_prepare_q8_tile_job(fpga_tile_job_t & job, const struct ggml_tensor * src0, const void *,
        const block_q8_0_t * act, int64_t row0, int rows, int64_t k0, int blocks, int64_t col, uint32_t tile_id, int bank,
        fpga_stage_totals_t *, fpga_prompt_weight_staging_t *, uint32_t weight_off, uint32_t scale_off) {
    if (!fill_job(job, src0, act, row0, rows, k0, blocks, col, tile_id, bank, weight_off, scale_off)) return false;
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
    return fill_job(l.job, src0, act, row0, rows, k0, blocks, col, tile_id, bank, weight_off, scale_off);
}
static bool fpga_p2_dma_pipeline_finalize(fpga_p2_dma_pipeline_lookahead_t &) { return true; }
static void fpga_p2_dma_pipeline_invalidate(fpga_p2_dma_pipeline_lookahead_t * l) { *l = {}; }
'''

CHECKS = r'''
static bool has(const char * text) { return g_log.find(text) != std::string::npos; }

static void reset(const char * env, const char * next_env = nullptr) {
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
    if (next_env) setenv("FPGA_NEXT_LOAD", next_env, 1); else unsetenv("FPGA_NEXT_LOAD");
    g_p2_resident_tiles.fill({});
    g_res_count = 0; g_res_next_off = RES_DDR_OFF; g_res_bad = nullptr;
    g_p2_weight_residency_epoch = 1;
    g_held.clear(); g_act_loads = g_scratch_words = 0;
#ifdef HAS_EARLY
    g_act_held = false; g_act_held_jobs = 0;
#endif
    g_load_done_ns = -1; g_max_start_delay_ns = g_late_at_load = 0; g_post_read = true; g_timed_starts = 0;
    g_log_moves = false; g_moves.clear(); g_next_fault.clear(); g_corrupt_col_beats = false;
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

// One decode matmul (m = 1): Q8_0 weights, one activation column and the graph node that writes the result.
struct mm_t {
    int n = 0, nb = 0;
    bool held = false;  // the PL has the activation as Q8
    std::vector<block_q8_0> weights;
    std::vector<block_q8_0_t> acts;
    std::vector<float> out, want;
    ggml_tensor src0, src1, node;
};
static void make_mm(mm_t & m, int n, int nb, uint32_t seed, int salt, const char * name) {
    m.n = n;
    m.nb = nb;
    m.weights.assign((size_t) n * (size_t) nb, block_q8_0());
    m.acts.assign((size_t) nb, block_q8_0_t());
    uint32_t x = seed * 2654435761U + 1U;
    const auto next = [&x]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (int8_t) (x >> 11); };
    for (auto & b : m.weights) for (auto & q : b.qs) q = next();
    for (auto & b : m.acts) for (auto & q : b.qs) q = next();
    m.out.assign((size_t) n, -1.0f);
    m.want.assign((size_t) n, 0.0f);
    m.src0 = {};
    m.src0.type = GGML_TYPE_Q8_0;
    m.src0.ne[0] = (int64_t) nb * 32; m.src0.ne[1] = n; m.src0.ne[2] = m.src0.ne[3] = 1;
    m.src0.nb[1] = (size_t) nb * sizeof(block_q8_0);
    m.src0.data = m.weights.data();
    m.src0.op_params[0] = salt;
    snprintf(m.src0.name, sizeof(m.src0.name), "%s", name);
    m.src1 = {};
    m.src1.type = GGML_TYPE_F32;
    m.src1.ne[0] = (int64_t) nb * 32; m.src1.ne[1] = 1;
    m.node = {};
    m.node.type = GGML_TYPE_F32;
    m.node.op = GGML_OP_MUL_MAT;
    m.node.src[0] = &m.src0;
    m.node.src[1] = &m.src1;
    m.node.data = m.out.data();
    m.node.nb[0] = sizeof(float);
    m.node.nb[1] = (size_t) n * sizeof(float);
}
// Through the production tile loop.
static bool run_mm(mm_t & m) {
    std::vector<float> accum;
    fpga_stage_totals_t totals = {};
#ifdef HAS_EARLY
    std::vector<block_q8_0_t> junk;  // what the host has for a held activation: blocks nobody may use
    if (m.held) {
        junk.assign((size_t) m.nb, block_q8_0_t());
        for (auto & b : junk) memset(b.qs, 0x5A, sizeof(b.qs));
        g_held = m.acts;
    }
    g_act_held = m.held;
    const bool ok = fpga_hw_q8_0_matmul_dma_to_ip_pipelined(&m.src0, &m.node, m.held ? junk : m.acts, &totals, "w", 0,
                                                            m.nb * 32, m.n, 1, m.nb, accum);
    g_act_held = false;
    assert(accum.empty());  // decode results go straight into dst
    return ok;
#else  // 7e1d2db still takes the unused activation scales
    return fpga_hw_q8_0_matmul_dma_to_ip_pipelined(&m.src0, &m.node, m.acts, {}, &totals, "w", 0, m.nb * 32, m.n, 1,
                                                   m.nb, accum);
#endif
}
// The same sums computed from the source data.
static void want_mm(mm_t & m) {
    m.want.assign((size_t) m.n, 0.0f);
    for (int row0 = 0; row0 < m.n; row0 += g_vpu_max_rows) {
        const int rows = std::min(g_vpu_max_rows, m.n - row0);
        for (int k0 = 0; k0 < m.nb;) {
            const int blocks = packed_q8_group_blocks_for_rows(rows, m.nb - k0);
            std::vector<uint8_t> act, scale(64), w;
            for (int b = 0; b < blocks; ++b) act.insert(act.end(), (uint8_t *) m.acts[(size_t) (k0 + b)].qs, (uint8_t *) m.acts[(size_t) (k0 + b)].qs + 32);
            for (size_t i = 0; i < scale.size(); ++i) scale[i] = (uint8_t) ((size_t) row0 * 31U + (size_t) k0 * 7U + i + (size_t) m.src0.op_params[0]);
            uint32_t scratch[4];
            fpga_p3_pack_scratch_words(&m.acts[(size_t) k0], blocks, scratch, 4);
            for (int row = 0; row < rows; ++row) {
                w.clear();
                for (int b = 0; b < blocks; ++b) {
                    const block_q8_0 & q = m.weights[(size_t) (row0 + row) * (size_t) m.nb + (size_t) (k0 + b)];
                    w.insert(w.end(), (const uint8_t *) q.qs, (const uint8_t *) q.qs + 32);
                }
                const int64_t q16 = q16_of(w.data(), act.data(), w.size(), scale.data(), scratch);
                m.want[(size_t) (row0 + row)] += (float) q16 * (1.0f / 65536.0f);
            }
            k0 += blocks;
        }
    }
}

struct run_t {
    bool ok;
    std::vector<float> out, want;
};
static run_t matmul(int n, int nb, int max_rows, int max_blocks, uint32_t seed) {
    g_vpu_max_rows = max_rows;
    g_packed_q8_max_blocks = max_blocks;
    static mm_t m;
    make_mm(m, n, nb, seed, 0, "w");
    const bool ok = run_mm(m);
    want_mm(m);
    return { ok, m.out, m.want };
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
        assert(g_max_load_reads <= 45);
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
        assert(!g_next_load_enabled && has("[NEXT_LOAD_INIT] enabled=0\n"));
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
        assert(g_next_load_enabled && has("[NEXT_LOAD_INIT] enabled=1\n"));
        fpga_early_load_close();
        assert(!g_early_load_enabled && g_dma2 == nullptr && g_open_fds == 0 && g_maps_live == 0);
        assert(!g_next_load_enabled && g_next_src0 == nullptr && g_next_load.src0 == nullptr);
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

// ----- chains of matmuls: the first tile of the next one is loaded while the last tile of this one computes -----
// Registers every tile of m as resident.
static void make_resident(mm_t & m) {
    for (int row0 = 0; row0 < m.n; row0 += g_vpu_max_rows) {
        const int rows = std::min(g_vpu_max_rows, m.n - row0);
        for (int k0 = 0; k0 < m.nb;) {
            const int blocks = packed_q8_group_blocks_for_rows(rows, m.nb - k0);
            const size_t qs_bytes = (((size_t) rows + 1U) / 2U) * (size_t) blocks * VPU_BLOCK_BEATS * 32U;
            const uint32_t qs_off = g_res_next_off;
            const uint32_t scale_off = qs_off + (uint32_t) ((qs_bytes + 4095U) & ~(size_t) 4095U);
            g_res_next_off = scale_off + 4096U;
            assert(g_res_count < g_p2_resident_tiles.size() && g_res_next_off <= g_ddr_map_size);
            pack_tile(&m.src0, row0, rows, k0, blocks, qs_off, scale_off);
            fpga_p2_resident_tile_t & t = g_p2_resident_tiles[g_res_count++];
            t = {};
            t.tensor = &m.src0; t.row0 = row0; t.rows = rows; t.k_block0 = k0; t.group_blocks = blocks;
            t.group_beats = blocks * VPU_BLOCK_BEATS; t.qs_bytes = qs_bytes; t.qs_off = qs_off; t.scale_off = scale_off;
            t.epoch = g_p2_weight_residency_epoch;
            t.seal = (uint32_t) g_res_count * 2U + 1U;
            k0 += blocks;
        }
    }
}
static size_t first_slot(const mm_t & m) {
    for (size_t i = 0; i < g_res_count; ++i) {
        if (g_p2_resident_tiles[i].tensor == &m.src0 && g_p2_resident_tiles[i].row0 == 0 && g_p2_resident_tiles[i].k_block0 == 0) return i;
    }
    assert(false);
    return 0;
}
// True if one of the moves reads the WEIGHT or the SCALE of m's first resident tile.
static bool loads_first_tile(const std::vector<xfer_t> & moves, const mm_t & m) {
    const fpga_p2_resident_tile_t & t = g_p2_resident_tiles[first_slot(m)];
    for (const xfer_t & x : moves) {
        const uint64_t off = x.src - DDR_BASE_PHYS;
        if ((x.src >= DDR_BASE_PHYS && off >= t.qs_off && off < t.qs_off + t.qs_bytes) || x.src == DDR_BASE_PHYS + t.scale_off) {
            return true;
        }
    }
    return false;
}

struct shape_t { int n, nb; };
// Matmuls of one graph, in order; the hint is called before each, as the node loop does.
struct chain_t {
    std::deque<mm_t> mm;                     // addresses are stable: the fake residency and the hint keep them
    std::vector<std::vector<xfer_t>> moves;  // DMA moves made while each matmul ran
    std::vector<int> act_loads, scratch_words;
    std::vector<std::vector<start_t>> starts;
    mm_t & add(int n, int nb, bool resident = true) {
        const int i = (int) mm.size();
        mm.emplace_back();
        char name[16];
        snprintf(name, sizeof(name), "w%d", i);
        make_mm(mm.back(), n, nb, 101U + (uint32_t) i, i + 1, name);
        if (resident) make_resident(mm.back());
        return mm.back();
    }
    bool run(size_t i) {
        std::vector<ggml_tensor *> nodes;
        for (mm_t & m : mm) nodes.push_back(&m.node);
        ggml_cgraph graph = {};
        graph.n_nodes = (int) nodes.size();
        graph.nodes = nodes.data();
        fpga_hint_next_matmul(&graph, (int) i);
        g_moves.clear();
        g_log_moves = true;
        g_act_loads = g_scratch_words = 0;
        const size_t first_start = g_starts_log.size();
        const bool ok = run_mm(mm[i]);
        g_log_moves = false;
        moves.push_back(g_moves);
        act_loads.push_back(g_act_loads);
        scratch_words.push_back(g_scratch_words);
        starts.emplace_back(g_starts_log.begin() + (std::ptrdiff_t) first_start, g_starts_log.end());
        return ok;
    }
    void run_all() {
        for (size_t i = 0; i < mm.size(); ++i) assert(run(i));
        for (mm_t & m : mm) {
            want_mm(m);
            assert(same_bits(m.out, m.want));
        }
        assert(!has("[ERROR]"));
        expect_idle();
        for (size_t i = 0; i < g_starts_log.size(); ++i) assert(g_starts_log[i].job == (uint32_t) i + 1U);  // ids in a row
    }
};

// One chain with the preload on and with FPGA_NEXT_LOAD=0.
static void check_chain(const std::vector<shape_t> & shapes, int max_rows, int max_blocks, long long ip_ns = 0,
                        long long ch2_ns = 2000, long long believed_us = 0, int want_late = -1) {
    std::vector<std::vector<float>> first_run;
    for (const char * next_env : { "1", "0" }) {
        reset(nullptr, next_env); init();
        g_vpu_max_rows = max_rows;
        g_packed_q8_max_blocks = max_blocks;
        g_ip_ns = ip_ns; g_ch_ns[2] = ch2_ns; g_believed_us = believed_us;
        const bool on = next_env[0] == '1';
        chain_t c;
        for (const shape_t & s : shapes) c.add(s.n, s.nb);
        c.run_all();
        const int handovers = (int) shapes.size() - 1;
        const fpga_early_stats_t & st = g_early_total;
        assert(st.next_loaded == (on ? handovers : 0) && st.next_used == st.next_loaded);
        assert(st.next_mismatch == 0 && st.next_skip == 0 && g_next_load.src0 == nullptr);
        for (size_t i = 1; i < c.mm.size(); ++i) {
            assert(loads_first_tile(c.moves[i - 1], c.mm[i]) == on);  // loaded by the matmul before
            assert(loads_first_tile(c.moves[i], c.mm[i]) == !on);     // and then not again
        }
        if (on) {
            for (size_t i = 0; i < g_starts_log.size(); ++i) assert(g_starts_log[i].bank == (int) (i & 1));
            for (mm_t & m : c.mm) first_run.push_back(m.out);
            assert(want_late < 0 || st.late == want_late);
        } else {
            for (size_t i = 0; i < c.mm.size(); ++i) assert(same_bits(c.mm[i].out, first_run[i]));
        }
    }
}

static void case_direct_dst() {  // T1: several column groups per row range, dst starts at -1
    static const int shapes[][4] = { { 24, 16, 8, 4 }, { 40, 9, 8, 3 }, { 300, 108, 256, 54 } };
    for (const auto & s : shapes) {
        reset("0"); init();
        const run_t old_order = matmul(s[0], s[1], s[2], s[3], 61U);
        assert(old_order.ok && same_bits(old_order.out, old_order.want));
        reset(nullptr); init();
        const run_t r = matmul(s[0], s[1], s[2], s[3], 61U);
        assert(r.ok && !has("[ERROR]") && same_bits(r.out, r.want) && same_bits(r.out, old_order.out));
    }
}

static void case_next_load() {  // T4
    check_chain({ { 40, 4 }, { 24, 4 } }, 8, 54);                  // same COL_BEATS
    check_chain({ { 40, 6 }, { 24, 3 } }, 8, 54);                  // B narrower
    check_chain({ { 40, 3 }, { 24, 6 } }, 8, 54);                  // B wider
    check_chain({ { 8, 4 }, { 24, 4 } }, 8, 54);                   // A has one tile
    check_chain({ { 24, 8 }, { 16, 7 }, { 24, 8 } }, 8, 4);        // two column groups per row range
    check_chain({ { 40, 4 }, { 24, 6 }, { 8, 3 }, { 32, 4 }, { 16, 8 }, { 40, 6 }, { 9, 5 }, { 8, 4 } }, 8, 54);
}

static void case_next_load_timing() {  // T5: X done before, during and after the load of B's first tile
    struct timing_t { long long ip_ns, ch2_ns, believed_us; int late; };
    static const timing_t timings[] = {  // late: every early load of A and B, and A's next load
        { 0, 2000, 0, 0 },     { 10000, 2000, 10, 0 }, { 10000, 2000, 0, 0 },
        { 60000, 2000, 60, 7 }, { 60000, 2000, 0, 7 },  { 0, 60000, 0, 7 },  { 10000, 60000, 0, 7 },
    };
    for (const timing_t & t : timings) {
        check_chain({ { 40, 4 }, { 24, 4 } }, 8, 54, t.ip_ns, t.ch2_ns, t.believed_us, t.late);
    }
}

static void case_next_load_mismatch() {  // T6
    for (const std::string how : { "tensor", "seal", "epoch", "prompt" }) {
        reset(nullptr); init();
        g_vpu_max_rows = 8;
        g_packed_q8_max_blocks = 54;
        chain_t c;
        c.add(40, 4);
        mm_t & b = c.add(24, 4);
        mm_t other;
        make_mm(other, 24, 4, 7U, 9, "other");
        make_resident(other);
        assert(c.run(0) && g_next_load.src0 == &b.src0 && g_early_total.next_loaded == 1);
        mm_t * run = &b;
        if (how == "tensor") run = &other;
        if (how == "seal") g_p2_resident_tiles[first_slot(b)].seal ^= 2U;
        if (how == "epoch") g_p2_resident_tiles[first_slot(b)].epoch += 1U;
        if (how == "prompt") assert(fpga_next_load_take(nullptr).src0 == nullptr && g_next_load.src0 == nullptr);
        g_next_src0 = nullptr;
        g_moves.clear();
        g_log_moves = true;
        assert(run_mm(*run));
        g_log_moves = false;
        want_mm(c.mm[0]);
        want_mm(*run);
        assert(!has("[ERROR]") && same_bits(c.mm[0].out, c.mm[0].want) && same_bits(run->out, run->want));
        assert(g_early_total.next_used == 0 && g_early_total.next_mismatch == 1 && g_next_load.src0 == nullptr);
        assert(has((std::string("[NEXT_LOAD] mismatch=") + (how == "seal" || how == "epoch" ? "tile" : "tensor")).c_str()));
        assert(loads_first_tile(g_moves, *run));  // the normal load
        expect_idle();
    }
}

static void case_next_load_skip() {  // T7
    std::vector<std::string> traces[2];
    for (int off = 0; off < 2; ++off) {
        reset(nullptr, off ? "0" : "1"); init();
        g_vpu_max_rows = 8;
        g_packed_q8_max_blocks = 54;
        chain_t c;
        c.add(40, 6, false);
        c.add(24, 4, false);  // not resident
        g_tracing = true;
        assert(c.run(0));
        g_tracing = false;
        traces[off] = g_trace;
        assert(g_early_total.next_skip == (off ? 0 : 1) && g_early_total.next_loaded == 0);
        assert(c.run(1));
        for (size_t i = 0; i < 2; ++i) {
            want_mm(c.mm[i]);
            assert(same_bits(c.mm[i].out, c.mm[i].want));
        }
        assert(!has("[ERROR]"));
        expect_idle();
    }
    assert(!traces[0].empty() && traces[0] == traces[1]);  // the same accesses in the same order

    reset(nullptr); init();
    g_vpu_max_rows = 8;
    g_packed_q8_max_blocks = 54;
    chain_t c;
    c.add(40, 4, false);
    mm_t & b = c.add(24, 4);
    g_res_bad = &b.src0;  // broken residency metadata
    assert(!c.run(0));
    assert(has("[ERROR] P2_RESIDENCY_HOST_METADATA_FAIL next_load") && g_next_load.src0 == nullptr);
    assert(g_prefetch_loads == 4);  // A's own early loads only
    for (const xfer_t & x : c.moves[0]) assert(x.src < DDR_BASE_PHYS + RES_DDR_OFF || x.src >= DDR_BASE_PHYS + g_ddr_map_size);
}

static void case_next_load_faults() {  // T8: each fault while B's first tile is loaded
    struct fault_t { const char * name; const char * log; };
    static const fault_t faults[] = {
        { "ch2_error", "ZDMA ch2 error" }, { "ch2_hang", "ZDMA ch2 completion timeout" },
        { "ch2_short", "ZDMA ch2 byte count mismatch" }, { "ch2_stuck", "" },
        { "reject", "DUAL_WEIGHT_HW_REJECT" }, { "bank_pre", "REG_BANK readback mismatch phase=pre" },
        { "bank_post", "REG_BANK readback mismatch phase=post" }, { "col_beats", "REG_COL_BEATS readback mismatch" },
    };
    for (const fault_t & f : faults) for (int slow = 0; slow < 2; ++slow) {
        reset(nullptr); init();
        g_vpu_max_rows = 8;
        g_packed_q8_max_blocks = 54;
        g_ip_ns = slow ? 60000 : 0;
        const std::string name = f.name;
        chain_t c;
        c.add(40, 4);
        c.add(24, 6);
        if (name == "col_beats") g_corrupt_col_beats = true; else g_next_fault = name;
        bool fatal = false, ok = false;
        try {
            ok = c.run(0);
        } catch (const std::runtime_error & e) {
            fatal = strstr(e.what(), "ZDMA channel 2 EN remained set") != nullptr;
            assert(fatal);
        }
        assert(g_faulted && !ok && g_next_load.src0 == nullptr);
        assert(fatal == (name == "ch2_stuck"));
        assert(g_starts_at_fault == 5 && (int) g_starts_log.size() == 5);  // all of A started, nothing after the fault
        if (!fatal) {
            assert(has("[ERROR]") && has(f.log));
            for (int ch = 0; ch < 3; ++ch) assert(chan_regs(ch).ZDMA_CH_CTRL2.v == 0U && !g_ch[ch].busy);
        }
        g_regs2.ZDMA_CH_CTRL2.v = 0U;
    }
}

static void case_next_load_switch() {  // T9
    reset(nullptr, "0"); init();
    assert(g_early_load_enabled && !g_next_load_enabled && has("[NEXT_LOAD_INIT] enabled=0\n"));
    reset(nullptr, ""); init();
    assert(g_next_load_enabled && has("[NEXT_LOAD_INIT] enabled=1\n"));
    reset("0", "1"); init();
    assert(!g_early_load_enabled && !g_next_load_enabled && has("[NEXT_LOAD_INIT] enabled=0\n"));
    reset(nullptr, "2");
    bool fatal = false;
    try { init(); } catch (const std::runtime_error & e) { fatal = strstr(e.what(), "FPGA_NEXT_LOAD accepts only 0 or 1") != nullptr; }
    assert(fatal && g_dma2_opens == 0);
}

static void case_hint() {  // T10
    mm_t kv_k, kv_v, f32_weight, f16_act, f16_dst, vocab, prompt, target;
    make_mm(kv_k, 8, 4, 1U, 0, "cache_k_l0 (view) (permuted)");
    make_mm(kv_v, 8, 4, 2U, 0, "cache_v_l0 (view)");
    make_mm(f32_weight, 8, 4, 3U, 0, "f32");
    f32_weight.src0.type = GGML_TYPE_F32;
    make_mm(f16_act, 8, 4, 4U, 0, "f16_act");
    f16_act.src1.type = GGML_TYPE_F16;
    make_mm(f16_dst, 8, 4, 5U, 0, "f16_dst");
    f16_dst.node.type = GGML_TYPE_F16;
    make_mm(vocab, 8, 4, 6U, 0, "output");
    vocab.src0.ne[1] = 262144;
    make_mm(prompt, 8, 4, 7U, 0, "blk.0.attn_q.weight");
    prompt.src1.ne[1] = 5;
    make_mm(target, 8, 4, 8U, 0, "blk.1.attn_q.weight");
    ggml_tensor other = {};  // not a MUL_MAT; its sources must not be read
    other.op = GGML_OP_ADD;
    other.type = GGML_TYPE_F32;

    std::vector<ggml_tensor *> nodes = { &other, &kv_k.node, &kv_v.node, &f32_weight.node, &f16_act.node, &f16_dst.node,
                                         &vocab.node, &other, &target.node, &other };
    ggml_cgraph g = {};
    const auto use = [&](std::vector<ggml_tensor *> & list) { g.n_nodes = (int) list.size(); g.nodes = list.data(); };
    reset(nullptr); init();
    use(nodes);
    fpga_hint_next_matmul(&g, 0);
    assert(g_next_src0 == &target.src0);
    fpga_hint_next_matmul(&g, 8);  // nothing after it
    assert(g_next_src0 == nullptr);
    std::vector<ggml_tensor *> many = { &other, &prompt.node, &target.node };
    use(many);
    g_next_src0 = &target.src0;
    fpga_hint_next_matmul(&g, 0);  // the next FPGA matmul has several columns
    assert(g_next_src0 == nullptr);
    fpga_hint_next_matmul(&g, 1);
    assert(g_next_src0 == &target.src0);
    reset(nullptr, "0"); init();
    use(nodes);
    g_next_src0 = &target.src0;
    fpga_hint_next_matmul(&g, 0);
    assert(g_next_src0 == nullptr);
}

// T11: W and X share a row range and both results are read during the load of B's first tile; channel 2 is fast,
// so only the order of the two reads keeps X from being added before W replaces dst.
static void case_w_then_x() {
    for (int nb : { 108, 74, 107 }) for (long long ip_ns : { 0LL, 60000LL }) {  // 54+54, 37+37, 54+53 (old order)
        reset(nullptr); init();
        g_vpu_max_rows = 256;
        g_packed_q8_max_blocks = 54;
        g_ch_ns[2] = 100;
        g_ip_ns = ip_ns;
        chain_t c;
        c.add(256, nb, false);
        c.add(256, 4);
        c.run_all();
        assert(g_early_total.next_loaded == 1 && g_early_total.next_used == 1 && g_early_total.next_mismatch == 0);
    }
}

// T12: matmuls whose activation the PL holds: MODE 0x31 on every tile and no ACT or SCRATCH traffic, for any column
// group; the other matmuls of the chain still load their own.
static void case_held() {
    static const int shapes[][4] = { { 8, 4, 8, 54 }, { 40, 4, 8, 54 }, { 24, 10, 8, 4 }, { 37, 7, 8, 3 }, { 512, 216, 256, 54 } };
    for (const char * env : { "1", "0" }) for (const auto & s : shapes) for (long long ip_ns : { 0LL, 60000LL }) {
        reset(env); init();
        g_vpu_max_rows = s[2];
        g_packed_q8_max_blocks = s[3];
        g_ip_ns = ip_ns;
        mm_t m;
        make_mm(m, s[0], s[1], 71U, 1, "held");
        m.held = true;
        assert(run_mm(m));
        want_mm(m);
        assert(!has("[ERROR]") && same_bits(m.out, m.want));
        expect_idle();
        assert(g_act_loads == 0 && g_scratch_words == 0 && g_early_total.act_early == 0);
        assert(g_act_held_jobs == (long long) g_starts_log.size() && g_p2_act_bank_reused_jobs == 0U);
        for (const start_t & start : g_starts_log) assert(start.mode == 0x31U);
    }
    for (const char * next_env : { "1", "0" }) for (const std::string order : { "hn", "nh", "hh", "hhnhn" }) for (int nb : { 4, 8 }) {
        reset(nullptr, next_env); init();
        g_vpu_max_rows = 8;
        g_packed_q8_max_blocks = 4;  // nb 4: one column group, ACT kept in both banks; nb 8: two groups
        chain_t c;
        for (char kind : order) c.add(24, nb).held = kind == 'h';
        c.run_all();
        const int tiles = 3 * nb / 4, handovers = (int) order.size() - 1;
        int held_tiles = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            const bool held = order[i] == 'h';
            const int loads = held ? 0 : nb == 4 ? 2 : tiles;
            assert(c.act_loads[i] == loads && c.scratch_words[i] == 4 * loads);
            assert((int) c.starts[i].size() == tiles);
            for (const start_t & start : c.starts[i]) assert(start.mode == (held ? 0x31U : 0x11U));
            held_tiles += held ? tiles : 0;
        }
        assert(g_act_held_jobs == held_tiles);
        assert(g_early_total.next_used == (next_env[0] == '1' ? handovers : 0) && g_early_total.next_mismatch == 0);
    }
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
    case_direct_dst();
    puts("T1 ok: decode writes dst directly, several column groups, accum stays empty");
    case_next_load();
    puts("T4 ok: first tile of the next matmul preloaded (same/narrower/wider COL_BEATS, one tile, chain of 8)");
    case_next_load_timing();
    puts("T5 ok: preload with X done before/during/after the load");
    case_next_load_mismatch();
    puts("T6 ok: other tensor, seal, epoch, prompt: normal load");
    case_next_load_skip();
    puts("T7 ok: not resident keeps the order; broken metadata fails the matmul with no preload");
    case_next_load_faults();
    puts("T8 ok: faults during the preload");
    case_next_load_switch();
    puts("T9 ok: FPGA_NEXT_LOAD switch");
    case_hint();
    puts("T10 ok: fpga_hint_next_matmul on a ggml_cgraph");
    case_w_then_x();
    puts("T11 ok: the tile before the last is read before the last");
    case_held();
    puts("T12 ok: activation held as Q8 in the PL, alone and in chains with normal matmuls");
    reset(nullptr); init();
    for (int tiles : { 2, 5, 27 }) expect_good((reset(nullptr), init(), matmul(tiles * 8, 4, 8, 54, 3U)), tiles);
    printf("T2 ok: START at most %lld ns after the load channels, over %d timed starts\n", g_max_start_delay_ns, g_timed_starts);
    assert(g_timed_starts > 0);
#endif
    return 0;
}
'''


# T2 and T8: what the early-load block does around its two REG_BANK readbacks and its START.
PROBES = r'''
static void probe_pre(bool next_matmul_load) {
    g_post_read = false;
    g_load_done_ns = -1;
    g_late_at_load = g_early_total.late;
    if (!next_matmul_load || g_next_fault.empty()) return;
    const std::string fault = g_next_fault;
    g_next_fault.clear();
    g_ch2_fault = fault == "ch2_error" ? 1 : fault == "ch2_hang" ? 2 : fault == "ch2_stuck" ? 3 : fault == "ch2_short" ? 4 : 0;
    g_inject_reject = fault == "reject";
    g_corrupt_bank_pre = fault == "bank_pre";
    g_corrupt_bank_post = fault == "bank_post";
}
static void probe_start() {
    assert(g_post_read && g_load_done_ns >= 0);  // after the phase=post readback
    if (g_early_total.late == g_late_at_load) {
        assert(g_ns - g_load_done_ns <= 3000);
        g_max_start_delay_ns = std::max(g_max_start_delay_ns, g_ns - g_load_done_ns);
        ++g_timed_starts;
    }
}
'''


def harness(source, early):
    constants = between("#define REG_BASE_PHYS", "static constexpr size_t  FPGA_P2_PACK_PARALLEL_MIN_BYTES", source)
    constants += between("static constexpr int P2_HOOK_READ_ROWS", "\n", source) + "\n"
    if early:
        constants += between("static const int64_t     g_vocab_projection_min_n", "\n", source) + "\n"
    assert constants.count("typedef uint32_t U32;") == 1
    constants = constants.replace("typedef uint32_t U32;", "typedef Reg U32;")
    types = definition("enum fpga_slot_state_t", source) + ";\n"
    types += "".join(typedef(n, source) for n in ("fpga_stage_totals_t", "fpga_tile_job_t",
                                                  "fpga_p2_dma_pipeline_lookahead_t", "fpga_token_timing_t",
                                                  "zdma_completion_info_t", "fpga_p2_resident_tile_t"))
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
        functions += take("static bool fpga_p2_prefetch_read_complete(")
        types += PROBES
        block = between(EARLY_BEGIN, EARLY_END, source)
        for phase in ("pre", "post"):  # fault injection at exactly these two readbacks
            read = "const uint32_t rb_%s = vpu_rd32(REG_BANK);" % phase
            assert block.count(read) == 1, read
            probe = "probe_pre(c.y == nullptr); " if phase == "pre" else ""
            done = "" if phase == "pre" else " g_post_read = true;"
            block = block.replace(read, "%sconst uint32_t rb_%s = vpu_rd32(REG_BANK) ^ bank_fault(g_corrupt_bank_%s);%s" %
                                  (probe, phase, phase, done))
        launch = "    const long long ip_start_ns = monotonic_now_ns();\n"
        assert block.count(launch) == 1, launch
        block = block.replace(launch, "    probe_start();\n" + launch)
        functions += block
        functions += take("static bool should_bypass_vocab_projection_to_cpu(", "static bool fpga_node_runs_on_fpga(",
                          'extern "C" void fpga_hint_next_matmul(')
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
    print("PASS test-fpga-early-load (cases 1-8, T1-T12)")
