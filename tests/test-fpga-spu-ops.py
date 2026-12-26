#!/usr/bin/env python3
"""TASK P1 SPU ops: drives real ggml graphs through the built libggml-cpu.so (its ggml-cpu.c and ops.cpp)
with FPGA_SPU_OPS=0 and 1. The harness replaces fpga_host.cpp: it compiles the production SPU block, extracted
from fpga_host.cpp, against a mock MY_IP window and a register model whose CTRL=1 runs a C++ emulator of RTL
contract TASK_exp1 section 3.4. The harness symbols interpose libggml-cpu.so's fpga_* entry points (PLT calls).

Checks:
- RMS_NORM(+MUL) and GEGLU: 0 bit mismatches against the CPU, for every ROPE FORM run.
- ROPE: mismatches per FORM 0/1/2; pass = at least one FORM gives 0 (x86 plumbing check).
- SOFT_MAX: max ulp and mismatch count (x86 expf is not the NEON form); fail above 2 ulp, on a wrong 0 position
  or on any NaN.
- Verify mode keeps the CPU output and reports per-op mismatches; fatal cases abort with their message.
- TASK X: graphs whose RMS_NORM or GEGLU result only feeds FPGA matmuls keep it in the PL. The matmul entry point is
  the production one; a CPU dot product stands in for the matmul core. Outputs equal those of FPGA_SPU_OPS=0.
Needs build_mem_linux (USE_FPGA=ON) built from this tree."""

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DUMP_DIR = Path("/tmp/fpga_op_dump")
REL = "ggml/src/ggml-cpu/fpga_host.cpp"
SOURCE = (ROOT / REL).read_text(encoding="utf-8").replace("\r\n", "\n")
CPU_C = (ROOT / "ggml/src/ggml-cpu/ggml-cpu.c").read_text(encoding="utf-8").replace("\r\n", "\n")
BIN = ROOT / "build_mem_linux/bin"


def definition(signature, source=SOURCE):
    """Body of the function whose signature starts with this text; declarations are skipped."""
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


def constant(name):
    m = re.search(r"static constexpr [\w:]+\s+" + name + r"\s*=\s*[^;]+;", SOURCE)
    assert m, name
    return m.group(0) + "\n"


def ordered_index(src, items):
    pos = [src.index(s) for s in items]
    assert pos == sorted(pos), ("order", items)


# ----- source checks -----
BEGIN = "// ===== TASK P1 SPU begin ====="
END = "// ===== TASK P1 SPU end ====="
assert SOURCE.count(BEGIN) == 1 and SOURCE.count(END) == 1
BLOCK = SOURCE[SOURCE.index(BEGIN):SOURCE.index(END) + len(END)] + "\n"
# RTL section 3.5 call order: gate, data writes, MODE/LEN/AUX, fence, CTRL=1, poll, OUT readback, CTRL=2.
call_src = definition("static bool spu_call(", BLOCK)
ordered_index(call_src, ["spu_wait_quiescent(c.mode)", "g_vpu + SPU_IN_BASE", "g_vpu + SPU_INB_BASE",
                         "g_vpu + SPU_MASK_BASE", "g_vpu + SPU_ROPE_BASE", "spu_run("])
run_src = definition("static bool spu_run(", BLOCK)
ordered_index(run_src, ["REG_SPU_MODE", "REG_SPU_LEN", "REG_SPU_AUX0", "REG_SPU_AUX3", "mmio_fence();",
                        "REG_SPU_CTRL, CTRL_START", "SPU_CTRL_ERROR", "SPU_CTRL_HOLD_VALID | SPU_CTRL_HOLD_BAD",
                        "spu_read_out(mode, g_spu_out", "st.read_us +=", "REG_SPU_CTRL, CTRL_CLEAR_DONE"])
assert "retry" not in run_src.lower().replace("never retried", "")
# TASK P1b OUT readback: one CTRL2.EN read, then the copy, then ldp from the DDR staging; every failure is fatal.
read_src = definition("static bool spu_read_out(", BLOCK)
ordered_index(read_src, ["g_spu_read_zdma && bytes >= SPU_ZDMA_MIN_BYTES", "g_dma->ZDMA_CH_CTRL2",
                         "ZDMA_CTRL2_EN", "channel busy at SPU call", "fpga_dma_copy(LMM_BASE_PHYS + (uint64_t) SPU_OPS_OUT_BASE,"
                         " DDR_BASE_PHYS + (uint64_t) SPU_OPS_OUT_DDR_OFF", "SPU ZDMA read failed",
                         "ddr_ptr(SPU_OPS_OUT_DDR_OFF, bytes)", "return true;", "g_vpu + SPU_OPS_OUT_BASE", "return false;"])
assert read_src.count("g_dma->ZDMA_CH_CTRL2") == 1 and "while" not in read_src
for c in ["SPU_OPS_OUT_DDR_OFF       = 0x003E0000;", "SPU_OPS_OUT_DDR_BYTES     = 0x00010000;",
          "SPU_ZDMA_MIN_BYTES    = 2048;"]:
    assert c in BLOCK, c
ordered_index(definition("static void fpga_spu_ops_init(", BLOCK),
              ['getenv("FPGA_SPU_READ")', 'FPGA_SPU_READ must be mmio or zdma', "read=%s zdma_min_bytes=%zu",
               "g_spu_ready = true;"])
gate_src = definition("static void spu_wait_quiescent(", BLOCK)
assert "SPU_STREAM_STATUS_QUIESCENT" in gate_src and "SPU_STREAM_P3_LOCK" in gate_src
assert "SPU_STREAM_P3_LOCK     = 1U << 5" in BLOCK
lock_src = definition("static void spu_dispatch(", BLOCK)
ordered_index(lock_src, ["pthread_mutex_lock(&g_mutex)", "switch (node->op)", "pthread_mutex_unlock(&g_mutex)"])
# The MY_IP map covers the SPU windows; DDR_REQUIRED_BYTES is unchanged.
assert "static constexpr size_t   DDR_REQUIRED_BYTES     = SPU_SCRATCH_END;" in SOURCE
assert 'map_uio_region("MY_IP", "FPGA_VPU_UIO", REG_BASE_PHYS, VPU_MAP_BYTES, VPU_MAP_BYTES, "MY_IP/VPU",\n' \
       "                        VPU_MAP_BYTES," in SOURCE
init = definition("int fpga_init(void)")
ordered_index(init, ["fpga_env_info_log();", "fpga_spu_ops_init(spu_caps);", "fpga_p2_pack_worker_start()"])
cleanup = definition("void fpga_cleanup(void)")
ordered_index(cleanup, ["fpga_op_profile_get(", "fpga_spu_ops_log(g_fpga_perf_decode.decode_tokens);"])
# ggml-cpu.c: the class is computed in every thread; only thread 0 runs the SPU; the fused MUL index is skipped
# before the abort check. A hold left by an aborted graph is dropped before the first node.
loop = definition("static thread_ret_t ggml_graph_compute_thread(void * data)", CPU_C)
ordered_index(loop, ["fpga_spu_graph_begin();", "for (int node_n = 0;",
                     "fpga_spu_cls = fpga_spu_node_class(cgraph, node_n);", "} else if (state->ith == 0) {",
                     "fpga_spu_run_node(cgraph, node_n);", "node_n++;", "cplan->abort_callback("])
assert "g_fpga_spu_ops_on    = fpga_spu_ops_env_enabled() != 0;" in CPU_C

PRELUDE = r'''
#include <pthread.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "fpga_host.h"
#include "quants.h"
'''

MOCK = r'''
static constexpr uint32_t SPU_CAPS_BOARD = 0x10007F01U;  // RTL section 3.2 expected value, FP32_SCALAR set
static uint32_t            g_spu_caps     = SPU_CAPS_BOARD;  // bit 15 as well when the bitstream has the Q8 modes
alignas(64) static uint8_t g_mem[VPU_MAP_BYTES];
static volatile uint8_t *  g_vpu          = g_mem;
static size_t              g_vpu_map_size = VPU_MAP_BYTES;
static pthread_mutex_t     g_mutex        = PTHREAD_MUTEX_INITIALIZER;

static void fpga_fatal(const char * fmt, ...) {
    fprintf(stderr, "[ERROR] ");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    fflush(stdout);
    abort();
}

static void fpga_log_line(bool, const char * tag, bool, const char * fmt, ...) {
    printf("[%s] ", tag);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}

static long long monotonic_now_us(void) {
    struct timespec ts = {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) ts.tv_sec * 1000000LL + (long long) ts.tv_nsec / 1000LL;
}

static inline void mmio_fence(void) {
    __sync_synchronize();
}

static void harness_fail(const char * what) {
    fprintf(stderr, "HARNESS FAIL: %s\n", what);
    abort();
}

// ----- DDR map and ZDMA channel (TASK P1b) -----
static uint8_t * g_ddr_mem      = static_cast<uint8_t *>(calloc(1, DDR_REQUIRED_BYTES));
static size_t    g_ddr_map_size = DDR_REQUIRED_BYTES;

static bool ddr_range_fits(uint32_t off, size_t bytes) {
    return bytes != 0U && (size_t) off <= g_ddr_map_size && bytes <= g_ddr_map_size - (size_t) off;
}
static uint8_t * ddr_ptr(uint32_t off, size_t bytes) {
    if (!ddr_range_fits(off, bytes)) harness_fail("ddr_ptr out of range");
    return g_ddr_mem + off;
}

struct dma_ctrl {
    uint32_t ZDMA_CH_CTRL2;
};
static dma_ctrl              g_dma_regs = {};
static volatile dma_ctrl *   g_dma      = &g_dma_regs;
static bool dma_is_mapped(void) { return true; }

struct zdma_model_t {
    bool      busy;    // CTRL2.EN set when the SPU readback looks at the channel
    bool      fail;    // fpga_dma_copy returns false
    long long copies;
    long long bytes;
};
static zdma_model_t Z = {};

// IP -> DDR copy of the OUT window. Afterwards the OUT window is poisoned, so a reader that still used MMIO after
// a ZDMA copy would see wrong data.
static bool fpga_dma_copy(uint64_t src_phys, uint64_t dst_phys, size_t bytes, const char * tag) {
    if (strcmp(tag, "SPU_OPS_OUT") != 0) harness_fail("unexpected ZDMA tag");
    if ((g_dma_regs.ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) harness_fail("ZDMA copy started on a busy channel");
    if (Z.fail) {
        fprintf(stderr, "[mock] ZDMA copy failure injected tag=%s bytes=%zu\n", tag, bytes);
        return false;
    }
    if (src_phys < (uint64_t) LMM_BASE_PHYS || dst_phys < DDR_BASE_PHYS) harness_fail("ZDMA address base");
    const uint64_t src_off = src_phys - (uint64_t) LMM_BASE_PHYS;
    const uint64_t dst_off = dst_phys - DDR_BASE_PHYS;
    if (src_off != 0x00410000U || bytes > 0x10000U || bytes % 4U != 0U) harness_fail("ZDMA source is not the OUT window");
    if (dst_off != 0x003E0000U || !ddr_range_fits((uint32_t) dst_off, bytes)) harness_fail("ZDMA destination");
    memcpy(g_ddr_mem + dst_off, g_mem + src_off, bytes);
    memset(g_mem + src_off, 0xA5, bytes);
    Z.copies++;
    Z.bytes += (long long) bytes;
    return true;
}

// ----- register model -----
struct reg_model_t {
    uint32_t  mode, len, aux[4];
    uint32_t  written;            // MODE, LEN, AUX0-3 written since the last clear_done
    uint32_t  ctrl;               // [1] done, [2] error, [15:8] code
    bool      gate_open_seen;     // a gate-open SPU_STREAM_STATUS read since the last clear_done
    int       gate_closed_left;   // closed reads (QUIESCENT=1, lock=1) left before the gate opens
    int       gate_closed_per_call;
    bool      stuck_gate;
    uint32_t  inject_error;
    long long status_reads;
    long long starts;
    long long clears;
};
static reg_model_t R = {};

// Q8_0 copy of the last GEGLU_Q8/RMSNORM_Q8 result (RTL contract TASK_geglu_q8_rmsnorm section 3).
struct hold_model_t {
    uint32_t                report = 1U << 16;  // what a Q8 command reports: bit 16 valid, bit 17 bad
    uint32_t                status = 0;         // CTRL bits 16/17; plain modes leave them as they are
    std::vector<block_q8_0> act;
    long long               matmuls = 0;        // run by the stand-in for the matmul core
    long long               held    = 0;        // of these with MODE bit 5
};
static hold_model_t H;

static void spu_emulate(void);

static uint32_t vpu_rd32(uint32_t off) {
    switch (off) {
        case REG_SPU_STREAM_STATUS:
            R.status_reads++;
            if (R.stuck_gate || R.gate_closed_left > 0) {
                if (R.gate_closed_left > 0) R.gate_closed_left--;
                return SPU_STREAM_STATUS_QUIESCENT | (1U << 5);
            }
            R.gate_open_seen = true;
            return SPU_STREAM_STATUS_QUIESCENT;
        case REG_SPU_CTRL: return R.ctrl | H.status;
        case 0xC0: return R.mode;
        case 0xD0: return R.len;
        case 0xE0: case 0xE4: case 0xE8: case 0xEC: return R.aux[(off - 0xE0) / 4];
        default: harness_fail("unexpected register read"); return 0;
    }
}

static void vpu_wr32(uint32_t off, uint32_t val) {
    switch (off) {
        case 0xC0: R.mode = val; R.written |= 1U; return;
        case 0xD0: R.len = val; R.written |= 2U; return;
        case 0xE0: case 0xE4: case 0xE8: case 0xEC:
            R.aux[(off - 0xE0) / 4] = val;
            R.written |= 4U << ((off - 0xE0) / 4);
            return;
        case REG_SPU_CTRL:
            if (val == CTRL_START) {
                if (!R.gate_open_seen) harness_fail("CTRL=1 without an open stream gate since the last call");
                if (R.written != 0x3FU) harness_fail("CTRL=1 before MODE/LEN/AUX0-3 were written");
                if (R.ctrl != 0U) harness_fail("CTRL=1 while done/error is still set");
                R.starts++;
                if (R.inject_error != 0U) {
                    R.ctrl = (R.inject_error << 8) | 4U;
                } else {
                    spu_emulate();
                }
                return;
            }
            if (val == CTRL_CLEAR_DONE) {
                if ((R.ctrl & 6U) == 0U) harness_fail("clear_done without done/error");
                R.ctrl             = 0;
                R.written          = 0;
                R.gate_open_seen   = false;
                R.gate_closed_left = R.gate_closed_per_call;
                R.clears++;
                return;
            }
            harness_fail("unexpected CTRL value");
            return;
        default: harness_fail("unexpected register write");
    }
}

// ----- RTL section 3.4 emulator (compiled with -ffp-contract=off: every step rounds as written) -----
static float mem_f32(uint32_t base, size_t i) {
    float v;
    memcpy(&v, g_mem + base + i * 4, 4);
    return v;
}
static void out_f32(size_t i, float v) {
    if (std::isnan(v)) {
        const uint32_t qnan = 0x7FC00000U;
        memcpy(&v, &qnan, 4);
    }
    memcpy(g_mem + 0x00410000 + i * 4, &v, 4);
}
static float bits_f32(uint32_t b) { float v; memcpy(&v, &b, 4); return v; }
static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }

static float neon_expf(float x) {  // one lane of vec.h ggml_v_expf (NEON), every vector op in order
    const float r = 0x1.8p23f;
    const float z = fmaf(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
    const uint32_t e = f32_bits(z) << 23;
    const float k = bits_f32(e + f32_bits(1.0f));
    const bool c = fabsf(n) > 126.0f;
    const float u = b * b;
    const float j = fmaf(fmaf(fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u,
                         0x1.ffffecp-1f * b);
    if (!c) return fmaf(k, j, k);
    const uint32_t d = n <= 0.0f ? 0x82000000U : 0U;
    const float s1 = bits_f32(d + 0x7f000000U);
    const float s2 = bits_f32(e - d);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}

static uint16_t f32_to_f16_rne(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000U;
    const uint32_t ax = x & 0x7FFFFFFFU;
    if (ax >= 0x7F800000U) return (uint16_t) (sign | (ax > 0x7F800000U ? 0x7E00U : 0x7C00U));
    if (ax >= 0x477FF000U) return (uint16_t) (sign | 0x7C00U);
    if (ax < 0x38800000U) return (uint16_t) (sign | (uint32_t) nearbyintf(bits_f32(ax) * 16777216.0f));
    const uint32_t mant = ax & 0x7FFFFFU;
    uint32_t h = ((((ax >> 23) - 127U + 15U)) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) h++;
    return (uint16_t) (sign | h);
}

static bool emu_check(uint32_t n, uint32_t rows, uint32_t mult, uint32_t max_n) {
    if (n == 0 || n % mult != 0 || n > max_n) { R.ctrl = (2U << 8) | 4U; return false; }
    if (rows == 0 || (uint64_t) rows * n > 16384U) { R.ctrl = (3U << 8) | 4U; return false; }
    return true;
}

static void spu_emulate(void) {
    const uint32_t n    = R.len;
    uint32_t       mode = R.mode;
    const bool     q8   = (mode == 0x14 || mode == 0x15) && (g_spu_caps & 0x8000U) != 0U;
    if (q8) {
        if (n % 32 != 0 || n > 8192 || (mode == 0x15 && R.aux[1] != 1U)) { R.ctrl = (2U << 8) | 4U; return; }
        mode     = mode == 0x14 ? 0x13 : 0x10;
        H.status = 0;
        H.act.clear();
    }
    switch (mode) {
        case 0x10: {
            const uint32_t rows = R.aux[1];
            if (!emu_check(n, rows, 4, 16384)) return;
            const float eps = bits_f32(R.aux[0]);
            for (uint32_t r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (uint32_t i = 0; i < n; ++i) {
                    const float x = mem_f32(0x00300000, r * n + i);
                    const float p = x * x;
                    sum += (double) p;
                }
                const float mean  = (float) (sum / (double) n);
                const float s     = mean + eps;
                const float rt    = sqrtf(s);
                const float scale = 1.0f / rt;
                for (uint32_t i = 0; i < n; ++i) {
                    const float y = mem_f32(0x00300000, r * n + i) * scale;
                    out_f32(r * n + i, y * mem_f32(0x00400000, i));
                }
            }
            break;
        }
        case 0x11: {
            const uint32_t rows = R.aux[1] & 0xFFFFU;
            const uint32_t form = (R.aux[1] >> 16) & 3U;
            if (!emu_check(n, rows, 8, 256)) return;
            if (form > 2U) { R.ctrl = (2U << 8) | 4U; return; }
            const uint32_t tab = 0x00420000U + (R.aux[0] & 1U) * 0x400U;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t i = 0; i < n / 2; ++i) {
                    const float x0 = mem_f32(0x00300000, r * n + i);
                    const float x1 = mem_f32(0x00300000, r * n + i + n / 2);
                    const float c  = mem_f32(tab, 2 * i);
                    const float s  = mem_f32(tab, 2 * i + 1);
                    float y0, y1;
                    if (form == 0) {
                        const float a = x0 * c, b = x1 * s, d = x0 * s, e = x1 * c;
                        y0 = a - b;
                        y1 = d + e;
                    } else if (form == 1) {
                        y0 = fmaf(x0, c, -(x1 * s));
                        y1 = fmaf(x0, s, x1 * c);
                    } else {
                        y0 = fmaf(-x1, s, x0 * c);
                        y1 = fmaf(x1, c, x0 * s);
                    }
                    out_f32(r * n + i, y0);
                    out_f32(r * n + i + n / 2, y1);
                }
            }
            break;
        }
        case 0x12: {
            const uint32_t rows = R.aux[1];
            if (!emu_check(n, rows, 4, 16384)) return;
            const float scale   = bits_f32(R.aux[0]);
            const bool  mask_en = (R.aux[2] & 1U) != 0U;
            std::vector<float> w(n), v(n);
            for (uint32_t r = 0; r < rows; ++r) {
                float mx = -INFINITY;
                for (uint32_t i = 0; i < n; ++i) {
                    float t = mem_f32(0x00300000, r * n + i) * scale;
                    if (mask_en) {
                        const bool keep = ((g_mem[0x00421000 + (i >> 3)] >> (i & 7)) & 1U) != 0U;
                        t = keep ? t + 0.0f : -INFINITY;
                    }
                    w[i] = t;
                    mx = std::max(mx, t);
                }
                double sum = 0.0;
                for (uint32_t i = 0; i < n; i += 4) {
                    for (uint32_t k = 0; k < 4; ++k) v[i + k] = neon_expf(w[i + k] - mx);
                    const float g = (v[i] + v[i + 1]) + (v[i + 2] + v[i + 3]);
                    sum += (double) g;
                }
                const float inv = (float) (1.0 / sum);
                for (uint32_t i = 0; i < n; ++i) out_f32(r * n + i, v[i] * inv);
            }
            break;
        }
        case 0x13: {
            if (!emu_check(n, 1, 4, 16384)) return;
            for (uint32_t i = 0; i < n; ++i) {
                const float a = mem_f32(0x00300000, i);
                const float b = mem_f32(0x00400000, i);
                float y;
                if (a <= -10.0f) {
                    y = 0.0f;
                } else if (a >= 10.0f) {
                    y = a * b;
                } else {
                    uint16_t t;
                    memcpy(&t, g_mem + 0x00430000 + 2U * f32_to_f16_rne(a), 2);
                    ggml_fp16_t h;
                    memcpy(&h, &t, 2);
                    y = ggml_fp16_to_fp32(h) * b;
                }
                out_f32(i, y);
            }
            break;
        }
        default:
            R.ctrl = (1U << 8) | 4U;
            return;
    }
    R.ctrl = 2U;
    if (q8) {
        H.status = H.report;
        if (H.report == 1U << 16) {
            H.act.resize(n / 32);
            quantize_row_q8_0(reinterpret_cast<const float *>(g_mem + 0x00410000), H.act.data(), n);
        }
    }
}
'''

STUBS = r'''
// ----- fpga_host.cpp entry points that ggml-cpu.c calls -----
extern "C" int fpga_init(void) {
    fpga_spu_ops_init(g_spu_caps);
    return 0;
}
extern "C" void fpga_cleanup(void) {}
extern "C" int fpga_get_sequence_position(void) { return 0; }

// ----- what the production fpga_try_matmul_extended() uses -----
static std::atomic<long long> g_matmul_hook_calls{ 0 };
static std::atomic<long long> g_q8_candidate_calls{ 0 };
static std::atomic<long long> g_q8_intentional_cpu_bypass_calls{ 0 };
static std::atomic<long long> g_q8_unavailable_cpu_fallback_calls{ 0 };
static long long g_fpga_count = 0, g_fpga_vpu_runs = 0, g_reject_count = 0, g_weight_cache_misses = 0;
static long long g_vocab_projection_bypass_count = 0, g_vocab_tail_start_us = 0, g_attention_bypass_count = 0;
static int       g_packed_q8_supported = 1;
static bool      g_act_held            = false;
static bool vpu_is_mapped(void) { return true; }
static bool ddr_is_mapped(void) { return true; }
static long long now_us(void) { return monotonic_now_us(); }
static void fpga_token_timing_begin(int, int64_t) {}
static void fpga_token_timing_accumulate(const fpga_stage_totals_t &, long long, const char *) {}

// Stands in for the PL matmul. With g_act_held the activation is the copy SPU holds, never src1->data.
static bool fpga_hw_q8_0_matmul_dma_to_ip(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                          fpga_stage_totals_t *, const char *, int) {
    const int64_t           k = src0->ne[0];
    std::vector<block_q8_0> act((size_t) (k / QK8_0));
    if (g_act_held && (src1->ne[1] != 1 || H.status != 1U << 16 || H.act.size() != act.size())) {
        harness_fail("held matmul without a usable hold");
    }
    for (int64_t j = 0; j < src1->ne[1]; ++j) {
        if (g_act_held) {
            act = H.act;
        } else {
            const char * x = static_cast<const char *>(src1->data) + j * src1->nb[1];
            quantize_row_q8_0(reinterpret_cast<const float *>(x), act.data(), k);
        }
        float * y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + j * dst->nb[1]);
        for (int64_t r = 0; r < src0->ne[1]; ++r) {
            ggml_vec_dot_q8_0_q8_0((int) k, y + r, 0, static_cast<const char *>(src0->data) + r * src0->nb[1], 0,
                                   act.data(), 0, 1);
        }
    }
    H.matmuls++;
    H.held += g_act_held ? 1 : 0;
    return true;
}
'''

MAIN = r'''
// ----- graphs -----
static std::mt19937 g_rng(12345);

static void fill(ggml_tensor * t, float lo, float hi, bool specials) {
    std::uniform_real_distribution<float> d(lo, hi);
    float * p = (float *) t->data;
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) p[i] = d(g_rng);
    if (specials) {
        const float sp[] = { 1e-40f, -3e-39f, 1e4f, -1e4f, 0.0f, -0.0f, 1.17549435e-38f, -2e-45f };
        for (int64_t i = 0; i < n; i += 37) p[i] = sp[(i / 37) % 8];
    }
}

static ggml_context * new_ctx(void) {
    ggml_init_params ip = { (size_t) 256 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) harness_fail("ggml_init");
    return ctx;
}

static void run(ggml_context * ctx, const char * outdir, const char * name, std::vector<ggml_tensor *> outs) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : outs) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    // A result that stays in the PL never reaches its buffer; garbage there shows up in the output of any reader.
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->view_src == nullptr) memset(t->data, 0x7F, ggml_nbytes(t));
    }
    if (ggml_graph_compute_with_ctx(ctx, gf, 4) != GGML_STATUS_SUCCESS) harness_fail("compute");
    for (size_t k = 0; k < outs.size(); ++k) {
        std::string path = std::string(outdir) + "/" + name + "_" + std::to_string(k) + ".bin";
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) harness_fail("open out");
        fwrite(outs[k]->data, 1, ggml_nbytes(outs[k]), f);
        fclose(f);
    }
}

static ggml_tensor * f32(ggml_context * ctx, int64_t a, int64_t b = 1, int64_t c = 1) {
    return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
}

static ggml_tensor * positions(ggml_context * ctx, std::vector<int32_t> p) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) p.size());
    memcpy(t->data, p.data(), p.size() * 4);
    return t;
}

static ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * ff, float base,
                          int mode = GGML_ROPE_TYPE_NEOX) {
    return ggml_rope_ext(ctx, x, pos, ff, (int) x->ne[0], mode, 32768, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

static ggml_tensor * causal_mask(ggml_context * ctx, int64_t n_kv, int64_t n_tok, int64_t p0, ggml_type type) {
    ggml_tensor * m = ggml_new_tensor_2d(ctx, type, n_kv, GGML_PAD(n_tok, GGML_KQ_MASK_PAD));
    for (int64_t t = 0; t < m->ne[1]; ++t) {
        for (int64_t j = 0; j < n_kv; ++j) {
            const bool keep = t < n_tok && j <= p0 + t && !(j % 61 == 5 && j < p0);  // causal plus some holes
            const float v = keep ? 0.0f : -INFINITY;
            if (type == GGML_TYPE_F32) ((float *) m->data)[t * n_kv + j] = v;
            else ((ggml_fp16_t *) m->data)[t * n_kv + j] = ggml_fp32_to_fp16(v);
        }
    }
    return m;
}

static bool spu_on(void) { return fpga_spu_ops_env_enabled() != 0; }

static void run_all(const char * outdir) {
    {   // RMS_NORM + MUL, fused: 1x1152 (decode), 4x256 (q_norm), 20x1152 (two calls)
        const int64_t shapes[3][2] = { { 1152, 1 }, { 256, 4 }, { 1152, 20 } };
        for (int s = 0; s < 3; ++s) {
            ggml_context * ctx = new_ctx();
            ggml_tensor * x = f32(ctx, shapes[s][0], shapes[s][1]);
            ggml_tensor * w = f32(ctx, shapes[s][0]);
            fill(x, -3.0f, 3.0f, true);
            fill(w, 0.5f, 1.5f, true);
            const long long calls0 = g_spu_stats[0].calls;
            run(ctx, outdir, (std::string("rms_mul_") + std::to_string(s)).c_str(),
                { ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w) });
            if (spu_on()) {
                const long long want = s == 2 ? 2 : 1;
                if (g_spu_stats[0].calls - calls0 != want) harness_fail("RMSNORM_MUL call count");
                if (memcmp(g_mem + 0x00400000, w->data, (size_t) shapes[s][0] * 4) != 0) {
                    harness_fail("fused RMS_NORM+MUL did not send the MUL weight to INB");
                }
            }
            ggml_free(ctx);
        }
    }
    {   // fused pair followed by another node (decode graph 1 for FPGA_OP_DUMP)
        ggml_context * ctx = new_ctx();
        ggml_tensor * x = f32(ctx, 1152);
        ggml_tensor * w = f32(ctx, 1152);
        fill(x, -3.0f, 3.0f, true);
        fill(w, 0.5f, 1.5f, true);
        ggml_tensor * y = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        run(ctx, outdir, "rms_mid", { y, ggml_add(ctx, y, x) });
        ggml_free(ctx);
    }
    {   // RMS_NORM with two users: not fused, weight 1.0 on the SPU, MUL and ADD on the CPU
        ggml_context * ctx = new_ctx();
        ggml_tensor * x = f32(ctx, 1152, 2);
        ggml_tensor * w = f32(ctx, 1152);
        fill(x, -2.0f, 2.0f, true);
        fill(w, 0.5f, 1.5f, false);
        ggml_tensor * r = ggml_rms_norm(ctx, x, 1e-6f);
        run(ctx, outdir, "rms_unfused", { ggml_mul(ctx, r, w), ggml_add(ctx, r, r) });
        if (spu_on()) {
            for (int i = 0; i < 1152; ++i) {
                if (mem_f32(0x00400000, (size_t) i) != 1.0f) harness_fail("unfused RMS_NORM weight is not 1.0");
            }
        }
        ggml_free(ctx);
    }
    {   // ROPE NEOX 4x256 heads at pos 0/7/300, K with 1 head, two freq bases, one with freq_factors
        ggml_context * ctx = new_ctx();
        ggml_tensor * q = f32(ctx, 256, 4, 3);
        ggml_tensor * k = f32(ctx, 256, 1, 3);
        ggml_tensor * ff = f32(ctx, 128);
        fill(q, -4.0f, 4.0f, true);
        fill(k, -4.0f, 4.0f, true);
        fill(ff, 1.0f, 8.0f, false);
        ggml_tensor * pos = positions(ctx, { 0, 7, 300 });
        run(ctx, outdir, "rope_prefill", { rope(ctx, q, pos, nullptr, 10000.0f), rope(ctx, k, pos, nullptr, 10000.0f),
                                           rope(ctx, q, pos, nullptr, 1000000.0f), rope(ctx, k, pos, ff, 1000000.0f) });
        ggml_free(ctx);
    }
    {   // ROPE decode: local, global, local layer (Q and K each); the two table sets are written once
        ggml_context * ctx = new_ctx();
        ggml_tensor * pos = positions(ctx, { 123 });
        std::vector<ggml_tensor *> outs;
        const float bases[3] = { 10000.0f, 1000000.0f, 10000.0f };
        for (float base : bases) {
            ggml_tensor * q = f32(ctx, 256, 4, 1);
            ggml_tensor * k = f32(ctx, 256, 1, 1);
            fill(q, -4.0f, 4.0f, true);
            fill(k, -4.0f, 4.0f, true);
            outs.push_back(rope(ctx, q, pos, nullptr, base));
            outs.push_back(rope(ctx, k, pos, nullptr, base));
        }
        const long long writes0 = g_spu_rope_writes;
        run(ctx, outdir, "rope_decode", outs);
        if (spu_on()) {
            printf("[HARNESS] rope_decode_table_writes=%lld\n", g_spu_rope_writes - writes0);
            if (g_spu_rope_writes - writes0 != 2) harness_fail("ROPE decode: expected 2 table writes for 6 calls");
        }
        ggml_free(ctx);
    }
    {   // SOFT_MAX 4 heads x 512 kv, 4 tokens, causal, F32 and F16 masks; decode 4 heads x 4096
        for (int m = 0; m < 3; ++m) {
            ggml_context * ctx = new_ctx();
            const int64_t n_kv  = m < 2 ? 512 : 4096;
            const int64_t n_tok = m < 2 ? 4 : 1;
            ggml_tensor * kq = f32(ctx, n_kv, n_tok, 4);
            fill(kq, -30.0f, 30.0f, true);
            ggml_tensor * mask = causal_mask(ctx, n_kv, n_tok, n_kv - n_tok - (m == 2 ? 100 : 0),
                                             m == 1 ? GGML_TYPE_F16 : GGML_TYPE_F32);
            run(ctx, outdir, (std::string("softmax_") + std::to_string(m)).c_str(),
                { ggml_soft_max_ext(ctx, kq, mask, 0.0625f, 0.0f) });
            ggml_free(ctx);
        }
    }
    {   // GEGLU 6912 (decode) and 3x6912 (two calls)
        for (int s = 0; s < 2; ++s) {
            ggml_context * ctx = new_ctx();
            ggml_tensor * a = f32(ctx, 6912, s == 0 ? 1 : 3);
            ggml_tensor * b = f32(ctx, 6912, s == 0 ? 1 : 3);
            fill(a, -12.0f, 12.0f, true);
            fill(b, -3.0f, 3.0f, true);
            run(ctx, outdir, (std::string("geglu_") + std::to_string(s)).c_str(), { ggml_geglu_split(ctx, a, b) });
            ggml_free(ctx);
        }
    }
    if (spu_on()) {
        if (R.starts != R.clears) harness_fail("every start needs one clear_done");
        if (R.status_reads < R.starts * (R.gate_closed_per_call + 1)) harness_fail("stream gate was not polled");
        printf("[HARNESS] starts=%lld status_reads=%lld\n", R.starts, R.status_reads);
        printf("[HARNESS] zdma_copies=%lld zdma_bytes=%lld\n", Z.copies, Z.bytes);
        fpga_spu_ops_log(1);
    } else if (R.starts != 0 || g_spu_ready) {
        harness_fail("FPGA_SPU_OPS=0 touched the SPU");
    }
}

// ----- TASK X: results that stay in the PL -----
static ggml_tensor * weight(ggml_context * ctx, int64_t k, int64_t n, const char * name = "blk.0.weight") {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
    ggml_set_name(t, name);
    block_q8_0 * b = static_cast<block_q8_0 *>(t->data);
    for (int64_t i = 0; i < k / QK8_0 * n; ++i) {
        b[i].d = ggml_fp32_to_fp16(1e-4f * (float) (1 + i % 5));
        for (int j = 0; j < QK8_0; j += 4) {
            const uint32_t v = (uint32_t) g_rng() & 0x7F7F7F7FU;  // 0..127, then half of them negative
            memcpy(b[i].qs + j, &v, 4);
            b[i].qs[j + 1] = (int8_t) -b[i].qs[j + 1];
            b[i].qs[j + 2] = (int8_t) -b[i].qs[j + 2];
        }
    }
    return t;
}

static ggml_tensor * input(ggml_context * ctx, int64_t n, int64_t rows = 1) {
    ggml_tensor * x = f32(ctx, n, rows);
    fill(x, -3.0f, 3.0f, true);
    return x;
}

static ggml_tensor * norm(ggml_context * ctx, ggml_tensor * x) {  // RMS_NORM + MUL, one SPU call
    ggml_tensor * w = f32(ctx, x->ne[0]);
    fill(w, 0.5f, 1.5f, false);
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
}

// After each graph: Q8 commands, matmuls that used the hold, all FPGA matmuls. bad_ops: Q8 commands when the PL
// reports every hold as bad.
static void expect_hold(const char * graph, long long q8_ops, long long held, long long matmuls, long long bad_ops) {
    static long long ops0 = 0, held0 = 0, matmuls0 = 0;
    const long long ops    = g_spu_hold_ops + g_spu_hold_bad;
    const bool      usable = g_spu_hold_enabled && H.report == SPU_CTRL_HOLD_VALID;
    if (ops - ops0 != (usable ? q8_ops : g_spu_hold_enabled ? bad_ops : 0) || H.held - held0 != (usable ? held : 0) ||
        H.matmuls - matmuls0 != matmuls || g_spu_hold_uses != 0) {
        fprintf(stderr, "graph %s: q8_ops=%lld held=%lld matmuls=%lld uses_left=%d\n", graph, ops - ops0,
                H.held - held0, H.matmuls - matmuls0, g_spu_hold_uses);
        harness_fail("held results");
    }
    ops0     = ops;
    held0    = H.held;
    matmuls0 = H.matmuls;
}

static void run_hold(const char * outdir) {
    {   // decode feed-forward: norm -> gate and up, GEGLU -> down; the post norm feeds an ADD
        ggml_context * ctx  = new_ctx();
        ggml_tensor *  x    = input(ctx, 1152);
        ggml_tensor *  in   = norm(ctx, x);
        ggml_tensor *  gate = ggml_mul_mat(ctx, weight(ctx, 1152, 6912), in);
        ggml_tensor *  up   = ggml_mul_mat(ctx, weight(ctx, 1152, 6912), in);
        ggml_tensor *  down = ggml_mul_mat(ctx, weight(ctx, 6912, 1152), ggml_geglu_split(ctx, gate, up));
        run(ctx, outdir, "ffn", { ggml_add(ctx, norm(ctx, down), x) });
        expect_hold("ffn", 2, 3, 3, 2);
        ggml_free(ctx);
    }
    {   // decode Q, K, V; the plain norm of Q runs while the hold still has two users
        ggml_context * ctx = new_ctx();
        ggml_tensor *  in  = norm(ctx, input(ctx, 1152));
        ggml_tensor *  q   = ggml_mul_mat(ctx, weight(ctx, 1152, 1024), in);
        ggml_tensor *  k   = ggml_mul_mat(ctx, weight(ctx, 1152, 256), in);
        ggml_tensor *  v   = ggml_mul_mat(ctx, weight(ctx, 1152, 256), in);
        run(ctx, outdir, "attn", { norm(ctx, ggml_reshape_2d(ctx, q, 256, 4)), k, v });
        expect_hold("attn", 1, 3, 3, 1);
        ggml_free(ctx);
    }
    {   // prompt: two rows
        ggml_context * ctx  = new_ctx();
        ggml_tensor *  in   = norm(ctx, input(ctx, 1152, 2));
        ggml_tensor *  gate = ggml_mul_mat(ctx, weight(ctx, 1152, 256), in);
        ggml_tensor *  up   = ggml_mul_mat(ctx, weight(ctx, 1152, 256), in);
        run(ctx, outdir, "rows2", { ggml_mul_mat(ctx, weight(ctx, 256, 64), ggml_geglu_split(ctx, gate, up)) });
        expect_hold("rows2", 0, 0, 3, 0);
        ggml_free(ctx);
    }
    {   // a matmul and an ADD read the result
        ggml_context * ctx = new_ctx();
        ggml_tensor *  in  = norm(ctx, input(ctx, 1152));
        run(ctx, outdir, "add_user", { ggml_add(ctx, ggml_mul_mat(ctx, weight(ctx, 1152, 1152), in), in) });
        expect_hold("add_user", 0, 0, 1, 0);
        ggml_free(ctx);
    }
    {   // the result is a graph output
        ggml_context * ctx = new_ctx();
        ggml_tensor *  in  = norm(ctx, input(ctx, 1152));
        run(ctx, outdir, "output", { in, ggml_mul_mat(ctx, weight(ctx, 1152, 64), in) });
        expect_hold("output", 0, 0, 1, 0);
        ggml_free(ctx);
    }
    {   // the matmul reads a view of the result
        ggml_context * ctx = new_ctx();
        ggml_tensor *  in  = norm(ctx, input(ctx, 1152));
        run(ctx, outdir, "view", { ggml_mul_mat(ctx, weight(ctx, 1152, 64), ggml_reshape_1d(ctx, in, 1152)) });
        expect_hold("view", 0, 0, 1, 0);
        ggml_free(ctx);
    }
    {   // matmuls that stay on the CPU: one-column vocabulary projection, weight named as the KV cache
        ggml_context * ctx = new_ctx();
        run(ctx, outdir, "vocab", { ggml_mul_mat(ctx, weight(ctx, 64, 65536), norm(ctx, input(ctx, 64))) });
        expect_hold("vocab", 0, 0, 0, 0);
        run(ctx, outdir, "kv", { ggml_mul_mat(ctx, weight(ctx, 256, 32, "cache_k_l0"), norm(ctx, input(ctx, 256))) });
        expect_hold("kv", 0, 0, 0, 0);
        ggml_free(ctx);
    }
    {   // the PL holds at most 8192 elements
        ggml_context * ctx = new_ctx();
        run(ctx, outdir, "max", { ggml_mul_mat(ctx, weight(ctx, 8192, 64), norm(ctx, input(ctx, 8192))) });
        expect_hold("max", 1, 1, 1, 1);
        run(ctx, outdir, "above_max", { ggml_mul_mat(ctx, weight(ctx, 8224, 64), norm(ctx, input(ctx, 8224))) });
        expect_hold("above_max", 0, 0, 1, 0);
        ggml_free(ctx);
    }
    {   // RMS_NORM without a MUL
        ggml_context * ctx = new_ctx();
        run(ctx, outdir, "no_mul", { ggml_mul_mat(ctx, weight(ctx, 1152, 64), ggml_rms_norm(ctx, input(ctx, 1152), 1e-6f)) });
        expect_hold("no_mul", 1, 1, 1, 1);
        ggml_free(ctx);
    }
    {   // a second result is ready while the first still has a user: the hold stays with the first
        ggml_context * ctx = new_ctx();
        ggml_tensor *  a   = norm(ctx, input(ctx, 1152));
        ggml_tensor *  b   = norm(ctx, ggml_mul_mat(ctx, weight(ctx, 1152, 1152), a));
        ggml_tensor *  y1  = ggml_mul_mat(ctx, weight(ctx, 1152, 64), b);
        ggml_tensor *  y2  = ggml_mul_mat(ctx, weight(ctx, 1152, 64), a);
        run(ctx, outdir, "two", { y1, y2 });
        expect_hold("two", 1, 2, 3, 2);
        ggml_free(ctx);
    }
    {   // a graph aborted right after the held result; the next run has other input data
        ggml_context * ctx = new_ctx();
        ggml_tensor *  x   = input(ctx, 1152);
        ggml_tensor *  y   = ggml_mul_mat(ctx, weight(ctx, 1152, 64), norm(ctx, x));
        ggml_cgraph *  gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_cplan           plan = ggml_graph_plan(gf, 4, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data      = work.data();
        plan.abort_callback = [](void *) { return true; };
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_ABORTED) harness_fail("graph was not aborted");
        fill(x, -3.0f, 3.0f, true);
        run(ctx, outdir, "abort", { y });
        expect_hold("abort", 2, 1, 1, 2);
        ggml_free(ctx);
    }
    if (spu_on()) {
        if (R.starts != R.clears) harness_fail("every start needs one clear_done");
        fpga_spu_ops_log(1);
    }
}

static void run_fatal(const char * which) {
    ggml_context * ctx = new_ctx();
    std::string w = which;
    if (w == "fa") {
        ggml_tensor * q = f32(ctx, 256, 1, 4);
        ggml_tensor * k = f32(ctx, 256, 32, 1);
        ggml_tensor * v = f32(ctx, 256, 32, 1);
        fill(q, -1, 1, false); fill(k, -1, 1, false); fill(v, -1, 1, false);
        run(ctx, "/tmp", "fatal", { ggml_flash_attn_ext(ctx, q, k, v, nullptr, 0.0625f, 0.0f, 0.0f) });
    } else if (w == "gelu") {
        ggml_tensor * x = f32(ctx, 64);
        fill(x, -1, 1, false);
        run(ctx, "/tmp", "fatal", { ggml_gelu(ctx, x) });
    } else if (w == "swiglu") {
        ggml_tensor * a = f32(ctx, 64);
        ggml_tensor * b = f32(ctx, 64);
        fill(a, -1, 1, false); fill(b, -1, 1, false);
        run(ctx, "/tmp", "fatal", { ggml_swiglu_split(ctx, a, b) });
    } else if (w == "badmask") {
        ggml_tensor * kq = f32(ctx, 64, 1, 4);
        fill(kq, -1, 1, false);
        ggml_tensor * mask = causal_mask(ctx, 64, 1, 63, GGML_TYPE_F32);
        ((float *) mask->data)[3] = 0.5f;
        run(ctx, "/tmp", "fatal", { ggml_soft_max_ext(ctx, kq, mask, 1.0f, 0.0f) });
    } else if (w == "ropenorm") {
        ggml_tensor * x = f32(ctx, 256, 4, 1);
        fill(x, -1, 1, false);
        run(ctx, "/tmp", "fatal", { rope(ctx, x, positions(ctx, { 1 }), nullptr, 10000.0f, 0) });
    } else if (w == "err5" || w == "stuck" || w == "plain" || w == "zbusy" || w == "zfail") {
        if (w == "err5") R.inject_error = 5;
        if (w == "stuck") R.stuck_gate = true;
        if (w == "zbusy") g_dma_regs.ZDMA_CH_CTRL2 = ZDMA_CTRL2_EN;
        if (w == "zfail") Z.fail = true;
        ggml_tensor * x = f32(ctx, 1152);
        ggml_tensor * g = f32(ctx, 1152);
        fill(x, -1, 1, false); fill(g, -1, 1, false);
        run(ctx, "/tmp", "fatal", { ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), g) });
    } else if (w == "hold_none" || w == "hold_both") {
        H.report = w == "hold_none" ? 0U : 3U << 16;
        run(ctx, "/tmp", "fatal", { ggml_mul_mat(ctx, weight(ctx, 1152, 64), norm(ctx, input(ctx, 1152))) });
    } else if (w == "hold_vocab" || w == "hold_attn") {
        // No graph gets here, because the hold is only taken for matmuls of the FPGA route. Called directly.
        const bool    attn = w == "hold_attn";
        ggml_tensor * x    = input(ctx, 32);
        ggml_tensor * y    = ggml_mul_mat(ctx, weight(ctx, 32, attn ? 32 : 65536), x);
        g_spu_hold_tensor  = x;
        g_spu_hold_uses    = 1;
        fpga_try_matmul_extended(y->src[0], x, y, 0, 0, 0, attn ? 1 : 0);
    }
    harness_fail("fatal case did not abort");
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    R.gate_closed_per_call = 2;
    R.gate_closed_left     = 2;
    ggml_cpu_init();
    const std::string which = argv[2];
    if (which.rfind("hold", 0) == 0 && which != "hold_old") g_spu_caps |= 0x8000U;  // hold_old: today's bitstream
    if (which == "hold_bad") H.report = 1U << 17;
    if (which == "all" || which == "hold" || which == "hold_old" || which == "hold_bad") {
        which == "all" ? run_all(argv[1]) : run_hold(argv[1]);
        printf("HARNESS DONE\n");
        return 0;
    }
    run_fatal(argv[2]);
    return 1;
}
'''

CONSTS = "".join(constant(n) for n in ["REG_SPU_CTRL", "REG_SPU_STREAM_STATUS", "SPU_STREAM_STATUS_QUIESCENT",
                                       "CTRL_START", "CTRL_CLEAR_DONE", "VPU_MAP_BYTES", "DDR_BASE_PHYS",
                                       "SPU_SCRATCH_BASE", "SPU_SCRATCH_END", "DDR_REQUIRED_BYTES", "ZDMA_CTRL2_EN",
                                       "ZDMA_CHAIN_MAX", "ZDMA_CHAIN_DST_OFF", "VPU_QK8_0"])
CONSTS += re.search(r"#define LMM_BASE_PHYS [^\n]+\n", SOURCE).group(0)
CONSTS += re.search(r"struct zdma_linear_dscr_t \{[^}]*\};\n", SOURCE).group(0)
HELPERS = definition("static void fpga_p2_residency_store(") + "\n\n" + \
          definition("static size_t fpga_p2_residency_mismatch(") + "\n"
CONSTS += "".join(re.findall(r"#define LOG[IE]\(.*\n", SOURCE))
CONSTS += re.search(r"static const int64_t\s+g_vocab_projection_min_n\s*=\s*65536;\n", SOURCE).group(0)
CONSTS += "using block_q8_0_t = block_q8_0;\n"
CONSTS += re.search(r"typedef struct \{\n    long long prep_us;[^}]*\} fpga_stage_totals_t;\n", SOURCE).group(0)
CONSTS += re.search(r"typedef struct \{[^}]*\} fpga_tensor_access_range_t;\n", SOURCE).group(0)
# The rule of the hold and the matmul entry point that has to agree with it.
ROUTE = "\n\n".join(definition(s) for s in ["static bool should_bypass_vocab_projection_to_cpu(",
                                            "static bool fpga_node_runs_on_fpga("]) + "\n\n"
MATMUL = "\n\n".join(definition(s) for s in [
    "static const char * tensor_name_or_unknown(", "static int infer_layer_id_from_name(",
    "static bool checked_size_add(", "static bool checked_size_mul(", "static bool fpga_tensor_access_range(",
    "static bool fpga_tensor_ranges_overlap(", "static bool fpga_validate_tensors(",
    'extern "C" int fpga_try_matmul_extended(']) + "\n"
HARNESS = PRELUDE + CONSTS + MOCK + HELPERS + ROUTE + BLOCK + STUBS + MATMUL + MAIN


def read_bins(d):
    out = {}
    for p in sorted(Path(d).glob("*.bin")):
        b = p.read_bytes()
        out[p.stem] = struct.unpack("<%dI" % (len(b) // 4), b)
    return out


def is_nan(b):
    return (b & 0x7FFFFFFF) > 0x7F800000


def ordered(b):
    return b if b < 0x80000000 else -(b & 0x7FFFFFFF)


def compare(ref, got):
    """(mismatches, max_ulp, nan_count, zero_position_errors); two NaNs match."""
    mism = maxulp = nans = zeros = 0
    for a, b in zip(ref, got):
        if is_nan(b):
            nans += 1
        if a == b or (is_nan(a) and is_nan(b)):
            continue
        mism += 1
        if (a & 0x7FFFFFFF) == 0 or (b & 0x7FFFFFFF) == 0:
            zeros += 1
        if not is_nan(a) and not is_nan(b):
            maxulp = max(maxulp, abs(ordered(a) - ordered(b)))
    return mism, maxulp, nans, zeros


def run(exe, outdir, case, env_extra):
    env = dict(os.environ)
    for k in ["FPGA_SPU_OPS", "FPGA_SPU_VERIFY", "FPGA_SPU_ROPE_FORM", "FPGA_SPU_READ", "FPGA_SPU_HOLD",
              "FPGA_OP_DUMP", "OMP_NUM_THREADS"]:
        env.pop(k, None)
    env.update(env_extra)
    os.makedirs(outdir, exist_ok=True)
    return subprocess.run([str(exe), str(outdir), case], env=env, capture_output=True, text=True, timeout=600)


def check_read_stats(tag, read, stdout):
    """FPGA_SPU_READ accounting: every OUT read is counted once; ZDMA reads match the mock ZDMA copies."""
    fails = []
    modes = {m: (int(c), int(z), int(o)) for m, c, z, o in
             re.findall(r"\[SPU_OPS\] mode=(\w+) calls=(\d+) .* zdma_reads=(\d+) mmio_reads=(\d+)", stdout)}
    copies = re.search(r"\[HARNESS\] zdma_copies=(\d+)", stdout)
    if len(modes) != 4 or copies is None:
        return [f"{tag}: missing [SPU_OPS] read stats or zdma_copies"]
    copies = int(copies.group(1))
    init = re.search(r"\[SPU_OPS_INIT\] .* read=(\w+) zdma_min_bytes=2048", stdout)
    if init is None or init.group(1) != read:
        fails.append(f"{tag}: [SPU_OPS_INIT] does not report read={read} zdma_min_bytes=2048")
    for m, (calls, z, o) in modes.items():
        if z + o != calls:
            fails.append(f"{tag} {m}: zdma_reads+mmio_reads={z + o} != calls={calls}")
    total_z = sum(z for _, z, _ in modes.values())
    if copies != total_z:
        fails.append(f"{tag}: mock ZDMA copies={copies} != sum zdma_reads={total_z}")
    if read == "mmio" and total_z != 0:
        fails.append(f"{tag}: read=mmio used ZDMA {total_z} times")
    if read == "zdma":
        for m in ["RMSNORM_MUL", "SOFTMAX", "GEGLU"]:
            if modes[m][1] == 0:
                fails.append(f"{tag} {m}: zdma_reads=0")
        if modes["ROPE_NEOX"][2] == 0:
            fails.append(f"{tag}: ROPE K reads (1 KiB < 2048 B) should stay on MMIO")
    return fails


def check_hold(exe, tmp):
    """TASK X: the same graphs with and without results held in the PL give the same bits."""
    ref_run = run(exe, Path(tmp) / "hold_ref", "hold", {"FPGA_SPU_OPS": "0"})
    if ref_run.returncode != 0 or "HARNESS DONE" not in ref_run.stdout:
        return [f"hold reference failed: {ref_run.stderr[-2000:]}"]
    ref   = read_bins(Path(tmp) / "hold_ref")
    fails = []
    # held, bad, dropped: None = hold off. GEGLU_Q8 runs once, in the feed-forward graph.
    cases = [("mmio", "hold", {}, (8, 0, 1)),
             ("zdma", "hold", {"FPGA_SPU_READ": "zdma", "FPGA_SPU_HOLD": "1"}, (8, 0, 1)),
             ("bad", "hold_bad", {}, (0, 9, 0)),
             ("FPGA_SPU_HOLD=0", "hold", {"FPGA_SPU_HOLD": "0"}, None),
             ("old bitstream", "hold_old", {}, None),
             ("verify", "hold", {"FPGA_SPU_VERIFY": "1"}, None),
             ("dump", "hold", {"FPGA_OP_DUMP": "1000"}, None)]
    for i, (tag, case, env, want) in enumerate(cases):
        out = Path(tmp) / f"hold_{i}"
        r = run(exe, out, case, {"FPGA_SPU_OPS": "1", **env})
        if r.returncode != 0 or "HARNESS DONE" not in r.stdout:
            fails.append(f"hold {tag}: run failed rc={r.returncode}: {r.stderr[-2000:]}")
            continue
        got    = read_bins(out)
        differ = [n for n in ref if got.get(n) != ref[n]] + [n for n in got if n not in ref]
        q8     = {m: (int(c), int(z) + int(o)) for m, c, z, o in
                  re.findall(r"\[SPU_OPS\] mode=(\w+_Q8) calls=(\d+) .* zdma_reads=(\d+) mmio_reads=(\d+)", r.stdout)}
        totals = re.findall(r"\[SPU_HOLD\] held=(\d+) bad=(\d+) dropped=(\d+)", r.stdout)
        on     = re.findall(r"\[SPU_OPS_INIT\] .* q8_hold=(\d)", r.stdout)
        if want is None:
            ok = on == ["0"] and not q8 and not totals
        else:
            held, bad, _ = want
            # A held result is not read back; a bad one is.
            ok = on == ["1"] and totals == [tuple(map(str, want))] and \
                q8 == {"GEGLU_Q8": (1, 1 if bad else 0), "RMSNORM_Q8": (held + bad - 1, bad - 1 if bad else 0)}
        print(f"hold {tag}: outputs={len(got)} differing={differ or 'none'} q8_hold={on} calls_reads={q8} "
              f"held_bad_dropped={totals} ({'ok' if ok and not differ else 'FAIL'})")
        if differ or not ok:
            fails.append(f"hold {tag}: outputs differ in {differ}, q8_hold={on} calls_reads={q8} totals={totals}")
    return fails


def expect_fatal(exe, tmp, tag, case, env, msg):
    r = run(exe, Path(tmp) / "fatal", case, env)
    ok = r.returncode != 0 and msg.lower() in r.stderr.lower() and "HARNESS FAIL" not in r.stderr
    print(f"fatal {tag}: {'ok' if ok else 'FAIL'}")
    return [] if ok else [f"fatal {tag}: rc={r.returncode} stderr={r.stderr[-500:]}"]


def main():
    for lib in ["libggml-cpu.so", "libggml-base.so"]:
        assert (BIN / lib).exists(), f"build {BIN} first (USE_FPGA=ON)"
    syms = subprocess.run(["nm", "-D", "--defined-only", str(BIN / "libggml-cpu.so")], check=True,
                          capture_output=True, text=True).stdout
    for s in ["ggml_cpu_rope_cache_for_node", "fpga_spu_node_class", "fpga_spu_run_node", "ggml_table_gelu_f16"]:
        assert s in syms, f"libggml-cpu.so lacks {s}: rebuild build_mem_linux from this tree"
    cxx = os.environ.get("CXX", "g++")
    inc = [f"-I{ROOT / p}" for p in ["ggml/include", "ggml/src", "ggml/src/ggml-cpu"]]
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "spu_ops_harness.cpp"
        src.write_text(HARNESS, encoding="utf-8")
        exe = Path(tmp) / "spu_ops_harness"
        subprocess.run([cxx, "-std=c++17", "-O2", "-g", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", *inc, str(src), "-o", str(exe), f"-L{BIN}", "-lggml-cpu",
                        "-lggml-base", f"-Wl,-rpath,{BIN}", "-rdynamic", "-pthread", "-lm"], check=True)

        ref_run = run(exe, Path(tmp) / "ref", "all", {"FPGA_SPU_OPS": "0"})
        assert ref_run.returncode == 0 and "HARNESS DONE" in ref_run.stdout, ref_run.stdout + ref_run.stderr
        ref = read_bins(Path(tmp) / "ref")
        assert len(ref) >= 18, sorted(ref)

        # FPGA_OP_DUMP of a fused RMS_NORM + MUL: src1 is the MUL's weight, dst is the MUL's result.
        for graph, name in [("0", "rms_mul_0_0"), ("1", "rms_mid_0")]:
            shutil.rmtree(DUMP_DIR, ignore_errors=True)
            out = Path(tmp) / f"dump{graph}"
            r = run(exe, out, "all", {"FPGA_SPU_OPS": "1", "FPGA_OP_DUMP": graph})
            assert r.returncode == 0 and "HARNESS DONE" in r.stdout, r.stdout + r.stderr
            dst = list(DUMP_DIR.glob("*_RMS_NORM_*_dst.bin"))
            assert len(dst) == 1 and not list(DUMP_DIR.glob("*_MUL_*")), sorted(DUMP_DIR.iterdir())
            assert dst[0].read_bytes() == (out / f"{name}.bin").read_bytes(), f"graph {graph}: dst is not the MUL"
            weight = Path(str(dst[0]).replace("_dst.bin", "_src1.bin"))
            assert weight.stat().st_size == 1152 * 4, "src1 is not the MUL weight"
            assert "fused_mul=" in Path(str(dst[0]).replace("_dst.bin", ".txt")).read_text()
        print("FPGA_OP_DUMP ok: fused RMS_NORM + MUL dumps the MUL result")

        results = {}
        for read in ["mmio", "zdma"]:
            rope_ok_forms = []
            for form in "012":
                tag = f"read={read} FORM {form}"
                r = run(exe, Path(tmp) / f"spu_{read}{form}", "all",
                        {"FPGA_SPU_OPS": "1", "FPGA_SPU_ROPE_FORM": form, "FPGA_SPU_READ": read})
                if r.returncode != 0 or "HARNESS DONE" not in r.stdout:
                    failures.append(f"{tag} run failed rc={r.returncode}: {r.stderr[-2000:]}")
                    continue
                got = read_bins(Path(tmp) / f"spu_{read}{form}")
                assert sorted(got) == sorted(ref)
                results[(read, form)] = got
                rope_mism = 0
                for name in sorted(ref):
                    mism, maxulp, nans, zeros = compare(ref[name], got[name])
                    if name.startswith(("rms", "geglu")):
                        print(f"{tag} {name}: n={len(ref[name])} mismatches={mism}")
                        if mism:
                            failures.append(f"{tag} {name}: {mism} mismatches (need 0)")
                    elif name.startswith("rope"):
                        print(f"{tag} {name}: n={len(ref[name])} mismatches={mism} max_ulp={maxulp}")
                        rope_mism += mism
                    else:
                        print(f"{tag} {name}: n={len(ref[name])} mismatches={mism} max_ulp={maxulp} "
                              f"nan={nans} zero_pos_err={zeros} (plumbing check, x86 expf != NEON)")
                        if maxulp > 2 or nans or zeros:
                            failures.append(f"{tag} {name}: max_ulp={maxulp} nan={nans} zero_pos_err={zeros}")
                if rope_mism == 0:
                    rope_ok_forms.append(form)
                for line in r.stdout.splitlines():
                    if line.startswith(("[SPU_OPS]", "[HARNESS]", "[SPU_GELU_TABLE]", "[SPU_OPS_INIT]")):
                        print(f"  {line}")
                failures += check_read_stats(tag, read, r.stdout)
            print(f"read={read}: ROPE forms with 0 mismatches on this x86 build: {rope_ok_forms or 'none'}")
            if not rope_ok_forms:
                failures.append(f"read={read} ROPE: no FORM matches the CPU")

            vform = rope_ok_forms[0] if rope_ok_forms else "1"
            v = run(exe, Path(tmp) / f"verify_{read}", "all", {"FPGA_SPU_OPS": "1", "FPGA_SPU_VERIFY": "1",
                                                                 "FPGA_SPU_ROPE_FORM": vform, "FPGA_SPU_READ": read})
            if v.returncode != 0 or "HARNESS DONE" not in v.stdout:
                failures.append(f"read={read} verify run failed: {v.stderr[-2000:]}")
            else:
                got = read_bins(Path(tmp) / f"verify_{read}")
                if any(got[n] != ref[n] for n in ref):
                    failures.append(f"read={read} verify mode changed the CPU output")
                stats = dict(re.findall(r"\[SPU_VERIFY\] op=(\w+) compared=\d+ mismatches=(\d+)", v.stdout))
                print(f"read={read} verify:", [l for l in v.stdout.splitlines()
                                               if l.startswith("[SPU_VERIFY] op=") and "compared" in l])
                for op in ["RMSNORM_MUL", "GEGLU", "ROPE_NEOX"]:
                    if stats.get(op) != "0":
                        failures.append(f"read={read} verify {op} mismatches={stats.get(op)}")
                failures += check_read_stats(f"read={read} verify", read, v.stdout)

            fatal = {"fa": "FLASH_ATTN_EXT would run softmax on the CPU", "gelu": "UNARY gelu must not run",
                     "swiglu": "GLU op swiglu must not run", "badmask": "mask value not 0/-inf",
                     "ropenorm": "ROPE: only NEOX", "err5": "error code=5 (STREAM_BUSY)",
                     "stuck": "stream gate not open"}
            for case, msg in fatal.items():
                failures += expect_fatal(exe, tmp, f"read={read} {case}", case,
                                         {"FPGA_SPU_OPS": "1", "FPGA_SPU_READ": read}, msg)

        # The same input read through ZDMA and through MMIO gives the same bits.
        for form in "012":
            if ("mmio", form) in results and ("zdma", form) in results:
                diff = [n for n in ref if results[("mmio", form)][n] != results[("zdma", form)][n]]
                print(f"FORM {form}: zdma vs mmio outputs differing: {diff or 'none'}")
                if diff:
                    failures.append(f"FORM {form}: zdma output differs from mmio in {diff}")

        failures += check_hold(exe, tmp)
        cpu_msg = "is only in the PL but its matmul runs on the CPU"
        for tag, case, env, msg in [
                ("FPGA_SPU_HOLD=2", "plain", {"FPGA_SPU_HOLD": "2"}, "FPGA_SPU_HOLD must be 0 or 1"),
                ("no hold bit", "hold_none", {}, "hold bits 16/17 not exclusive after DONE"),
                ("both hold bits", "hold_both", {}, "hold bits 16/17 not exclusive after DONE"),
                ("held src1 of the vocabulary matmul", "hold_vocab", {}, cpu_msg),
                ("held src1 of an attention matmul", "hold_attn", {}, cpu_msg)]:
            failures += expect_fatal(exe, tmp, tag, case, {"FPGA_SPU_OPS": "1", **env}, msg)

        # TASK P1b fatal cases: bad FPGA_SPU_READ, busy ZDMA channel, failed ZDMA copy. No MMIO fallback.
        failures += expect_fatal(exe, tmp, "FPGA_SPU_READ=foo", "plain", {"FPGA_SPU_OPS": "1", "FPGA_SPU_READ": "foo"},
                                 "FPGA_SPU_READ must be mmio or zdma (got 'foo')")
        failures += expect_fatal(exe, tmp, "zdma channel busy", "zbusy", {"FPGA_SPU_OPS": "1", "FPGA_SPU_READ": "zdma"},
                                 "SPU ZDMA read: channel busy at SPU call")
        failures += expect_fatal(exe, tmp, "zdma copy failed", "zfail", {"FPGA_SPU_OPS": "1", "FPGA_SPU_READ": "zdma"},
                                 "SPU ZDMA read failed bytes=4608")
        # The same injections are not reached with mmio: the run completes the graph (and then reports no abort).
        for case in ["zbusy", "zfail"]:
            r = run(exe, Path(tmp) / "fatal", case, {"FPGA_SPU_OPS": "1", "FPGA_SPU_READ": "mmio"})
            ok = r.returncode != 0 and "fatal case did not abort" in r.stderr
            print(f"read=mmio {case}: ZDMA not used ({'ok' if ok else 'FAIL'})")
            if not ok:
                failures.append(f"read=mmio {case}: rc={r.returncode} stderr={r.stderr[-500:]}")
        r = run(exe, Path(tmp) / "fatal", "fa", {"FPGA_SPU_OPS": "0"})
        if r.returncode == 0 or "fatal case did not abort" not in r.stderr:
            failures.append("FPGA_SPU_OPS=0: FLASH_ATTN_EXT should run on the CPU")
        else:
            print("FPGA_SPU_OPS=0 fa: runs on the CPU (ok)")

    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
