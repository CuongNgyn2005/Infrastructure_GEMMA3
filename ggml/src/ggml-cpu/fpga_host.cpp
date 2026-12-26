/*
 * KR260 Linux host bridge: Q8_0 model weights x F32 activations -> F32 output.
 *
 * P2: FPGA scale-and-accumulate path. The VPU (vector processing unit) computes
 * integer dot products; the SPU scaling unit applies paired FP16
 * weight/activation scales and returns Q16.16 (16 fractional bits) row sums.
 * The host converts those sums to F32 and accumulates across column tiles.
 * Decode (one activation column) uses P3 split scales: weight scales in the
 * parameter window, activation scales in SCRATCH written over MMIO.
 *
 * Mechanisms: validate/map hardware, quantize activations, pack/reuse tiles,
 * transfer through ZDMA (direct memory access), launch/wait/drain FPGA jobs,
 * and assemble results. P2 requires ping-pong across two banks. For decode,
 * three helper threads pack the next tile, its WEIGHT is prefetched into the
 * idle bank while the IP computes, and the previous result is read in chunks
 * from the ZDMA poll hook. Ownership, synchronization, completion checks and
 * error cleanup stay with these steps. Any FPGA failure aborts; there is no
 * silent CPU fallback.
 *
 * Environment: FPGA_P2_RESIDENCY_MB, FPGA_P2_CYCLE_PHASES, FPGA_VPU_UIO,
 * FPGA_DDR_UIO, FPGA_DMA_UIO (FPGA_DMA_PROFILE is read by fpga_log.cpp,
 * FPGA_BW_REPORT by fpga_bandwidth.cpp).
 * Shared log output and token-report formatting live in fpga_log.cpp.
 */

#include "fpga_host.h"
#include "fpga_bandwidth.h"
#include "fpga_log.h"
#include "fpga_q8_layout.h"
#include "fpga_q8_pack.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "quants.h"

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string>
#include <vector>

extern "C" char ** environ;

// ===== 1. Constants and register map =====

#define FPGA_HOST_TRACE_VERSION "kr260-gemma3-q8-v97-host-stream"

#define REG_BASE_PHYS 0x00000000A0000000LL
#define LMM_BASE_PHYS 0x00000000A0000000LL

#define DMA_BASE_PHYS 0x00000000fd500000LL
// The ZDMA UIO resource is exactly one page; a larger map would cross into another peripheral.
#define DMA_MMAP_SIZE 0x0000000000001000LL

// Reserved 2 GiB high-DDR window [0x800000000, 0x880000000), exposed as the ddr_high UIO resource.
static constexpr uint64_t DDR_BASE_PHYS     = 0x0000000800000000ULL;
static constexpr size_t   DDR_REGION_SIZE   = 0x0000000080000000ULL;  // 2 GiB
static constexpr uint64_t DDR_END_EXCLUSIVE = DDR_BASE_PHYS + (uint64_t) DDR_REGION_SIZE;

#define LOGI(fmt, ...)     fpga_log_line(true, "INFO", false, fmt, ##__VA_ARGS__)
#define LOGPROOF(fmt, ...) fpga_log_line(true, "INFO", true, fmt, ##__VA_ARGS__)
#define LOGE(fmt, ...)     fpga_log_line(true, "ERROR", true, fmt, ##__VA_ARGS__)

static constexpr uint32_t REG_CTRL                    = 0x00000000;
static constexpr uint32_t REG_STATUS                  = 0x00000010;
static constexpr uint32_t REG_ROWS                    = 0x00000020;
static constexpr uint32_t REG_COLS                    = 0x00000030;
static constexpr uint32_t REG_COL_BEATS               = 0x00000040;
static constexpr uint32_t REG_SCALE                   = 0x00000050;
static constexpr uint32_t REG_MODE                    = 0x00000060;
static constexpr uint32_t REG_LIMITS                  = 0x00000070;
static constexpr uint32_t REG_PROGRESS                = 0x00000080;
static constexpr uint32_t REG_CAPS                    = 0x00000090;
static constexpr uint32_t REG_STREAM_PROTOCOL_VERSION = 0x000000F4;
static constexpr uint32_t REG_BITSTREAM_ID            = 0x000000F8;
static constexpr uint32_t REG_P2_STREAM_ABI           = 0x000000FC;  // P2 ABI is separate from the VPU1 identity
static constexpr uint32_t REG_P3_SPLIT_SCALE_ABI      = 0x00000200;
static constexpr uint32_t REG_P3_STREAM_STATUS        = 0x0000021C;
static constexpr uint32_t REG_P3_REJECT_COUNT         = 0x00000218;
static constexpr uint32_t  P3_SPLIT_SCALE_ABI_ID   = 0x50330001U;
static constexpr uint32_t  P3_BANK_BYTES           = 0x00008000U;
static constexpr uint32_t  P3_SCALES_PER_WORD      = 8U;
static constexpr uint32_t  P3_STATUS_LOCK_VALID    = 1U << 4;
static constexpr uint32_t  P3_STATUS_SPLIT_ENABLE  = 1U << 7;
static constexpr long long P3_LOCK_WAIT_TIMEOUT_US = 10000;
static constexpr uint32_t REG_BANK                   = 0x00000100;
static constexpr uint32_t REG_JOB_ID                  = 0x00000110;
static constexpr uint32_t REG_BANK_STAT               = 0x00000120;
static constexpr uint32_t REG_ACTIVE_JOB              = 0x00000130;
static constexpr uint32_t REG_DONE_JOB                = 0x00000140;
static constexpr uint32_t REG_SLOT_STATE              = 0x00000150;
static constexpr uint32_t REG_TENSOR_ID               = 0x00000160;
static constexpr uint32_t REG_ROW0                    = 0x00000170;
static constexpr uint32_t REG_K_BLOCK0                = 0x00000180;
static constexpr uint32_t REG_GROUP_BLOCKS            = 0x00000190;
static constexpr uint32_t REG_TOKEN_ID                = 0x000001A0;
static constexpr uint32_t REG_DESC_FLAGS              = 0x000001B0;
static constexpr uint32_t REG_SPU_CAPS                = 0x000000F0;
static constexpr uint32_t REG_SPU_STREAM_COUNT        = 0x000001C0;
static constexpr uint32_t REG_SPU_STREAM_DONE         = 0x000001C4;
static constexpr uint32_t REG_SPU_STREAM_DROP         = 0x000001D0;
static constexpr uint32_t REG_SPU_STREAM_OUT          = 0x000001D4;
static constexpr uint32_t REG_SPU_STREAM_ERROR        = 0x000001D8;
static constexpr uint32_t REG_SPU_STREAM_LAST_JOB     = 0x000001E8;
static constexpr uint32_t REG_SPU_STREAM_LAST_BANK    = 0x000001EC;
static constexpr uint32_t REG_SPU_STREAM_STATUS       = 0x000001F8;
static constexpr uint32_t REG_STREAM_MODE             = 0x000001FC;
static constexpr uint32_t REG_SPU_CTRL                = 0x000000A0;

static constexpr uint32_t CTRL_START      = 0x00000001;
static constexpr uint32_t CTRL_CLEAR_DONE = 0x00000002;
static constexpr uint32_t STATUS_DONE     = 0x00000001;
static constexpr uint32_t STATUS_BUSY     = 0x00000002;
static constexpr uint32_t STATUS_ERROR    = 0x00000004;
static constexpr uint32_t BANK_STAT_BUSY  = 0x00010000;

static constexpr uint32_t ACT_BASE               = 0x00010000;
static constexpr uint32_t ACT_END                = 0x00020000;
static constexpr uint32_t WEIGHT_BASE            = 0x00100000;
static constexpr uint32_t WEIGHT_END             = 0x00200000;
static constexpr uint32_t WEIGHT_EVEN_IP_OFF       = 0x00180000;  // compact even pairs, port 1
static constexpr uint32_t DUAL_WINDOW_BYTES        = 0x00040000;
static constexpr uint64_t DUAL_P2_ODD_PHYS         = 0x00000000B0100000ULL;  // compact odd pairs, port 2
static constexpr uint32_t RESULT_BASE            = 0x00200000;
static constexpr uint32_t RESULT_END             = 0x00210000;
static constexpr uint32_t SPU_OUT_BASE           = 0x00340000;
static constexpr uint32_t SPU_OUT_END            = 0x00380000;
static constexpr uint32_t SPU_PARAM_BASE         = 0x00380000;
static constexpr uint32_t SPU_PARAM_END          = 0x003C0000;
static constexpr uint32_t SPU_SCRATCH_BASE       = 0x003C0000;
static constexpr uint32_t SPU_SCRATCH_END        = 0x00400000;
// TASK P1: the MY_IP map also covers the SPU windows (INB/OUT/ROPE/MASK/GELU) up to 0x450000.
static constexpr size_t   VPU_MAP_BYTES          = 0x00450000;
// Pipeline source slots: disjoint from each other and from the fixed PL destination windows.
static constexpr uint32_t P2_PIPELINE_WEIGHT_SLOT_BYTES = 512U * 1024U;
static constexpr uint32_t P2_PIPELINE_SCALE_SLOT_BYTES  = 64U * 1024U;
static constexpr uint32_t P2_PIPELINE_WEIGHT_SLOT_COUNT = 2U;
static constexpr uint32_t P2_PIPELINE_SCALE_SLOT_COUNT  = 2U;
static_assert(WEIGHT_BASE + P2_PIPELINE_WEIGHT_SLOT_BYTES * P2_PIPELINE_WEIGHT_SLOT_COUNT == WEIGHT_END,
              "P2 pipeline weight slots must fill only the existing weight staging window");
static_assert(SPU_PARAM_BASE + P2_PIPELINE_SCALE_SLOT_BYTES * P2_PIPELINE_SCALE_SLOT_COUNT <= SPU_PARAM_END,
              "P2 pipeline scale slots must stay inside the existing SPU_PARAM staging window");
static_assert((WEIGHT_BASE % alignof(uint32_t)) == 0U, "WEIGHT_BASE must be 32-bit aligned");
static_assert(SPU_PARAM_BASE + 2U * P3_BANK_BYTES <= SPU_SCRATCH_BASE, "P3 PARAM banks overlap SCRATCH");
static_assert(SPU_SCRATCH_BASE + 2U * P3_BANK_BYTES <= 0x00400000U, "P3 SCRATCH banks exceed window");
static_assert(16384U * sizeof(uint16_t) == P3_BANK_BYTES, "P3 PARAM bank capacity");
static_assert(P3_BANK_BYTES <= P2_PIPELINE_SCALE_SLOT_BYTES, "P3 scale staging capacity");
// Every MY_IP register and local-memory window used here lies below SPU_SCRATCH_END.
static constexpr size_t   DDR_REQUIRED_BYTES     = SPU_SCRATCH_END;
static constexpr uint32_t WEIGHT_CACHE_BASE      = 0x01000000;
static constexpr uint32_t P2_WEIGHT_RESIDENCY_END = 0x2D000000;
static constexpr size_t   WEIGHT_CACHE_ALIGN     = 4096;
static_assert((DDR_BASE_PHYS & 0xFFFULL) == 0ULL, "DDR_BASE_PHYS must be page aligned");
static_assert((DDR_REGION_SIZE & 0xFFFULL) == 0ULL, "DDR_REGION_SIZE must be page aligned");
static_assert(DDR_BASE_PHYS >= 0x0000000800000000ULL && DDR_END_EXCLUSIVE <= 0x0000000880000000ULL,
              "KR260 FPGA DDR carveout must stay inside reserved high DDR");
static_assert(DDR_REQUIRED_BYTES <= DDR_REGION_SIZE, "FPGA scratch windows exceed the reserved DDR carveout");
static_assert((uint64_t) WEIGHT_CACHE_BASE < (uint64_t) DDR_REGION_SIZE,
              "weight-cache base lies outside the reserved DDR carveout");
// Fixed, non-evicting directory of sealed tiles; never msync()s.
// A 2 GiB window froze the KR260 (3b8304d): keep the 704 MiB ceiling.
static constexpr long long P2_WEIGHT_RESIDENCY_MAX_MB     = 704;
static constexpr long long P2_WEIGHT_RESIDENCY_DEFAULT_MB = 704;
static constexpr long long P2_WEIGHT_RESIDENCY_MIN_MB     = 32;
static constexpr long long P2_WEIGHT_RESIDENCY_STEP_MB    = 16;
// Pair-interleaved layout version; part of the seal so a row-major v1 tile is never reused.
static constexpr uint32_t P2_WEIGHT_RESIDENCY_LAYOUT_V2        = 2U;
static constexpr size_t   P2_WEIGHT_RESIDENCY_SLOT_CAPACITY    = 4096U;
static constexpr size_t   P2_WEIGHT_RESIDENCY_INDEX_BUCKETS    = 16384U;  // capped linear probing
static constexpr size_t   P2_WEIGHT_RESIDENCY_INDEX_MAX_PROBES = 8U;
static constexpr uint32_t P2_WEIGHT_RESIDENCY_NO_SLOT          = UINT32_MAX;
static constexpr uint32_t P2_WEIGHT_RESIDENCY_INVALID_SLOT     = UINT32_MAX - 1U;
static_assert(P2_WEIGHT_RESIDENCY_INDEX_BUCKETS >= 4U * P2_WEIGHT_RESIDENCY_SLOT_CAPACITY,
              "P2 residency index must have at least four buckets per sealed slot");
static_assert((uint64_t) P2_WEIGHT_RESIDENCY_END - (uint64_t) WEIGHT_CACHE_BASE ==
                  (uint64_t) P2_WEIGHT_RESIDENCY_MAX_MB * 1024ULL * 1024ULL,
              "P2 residency budget must remain inside [0x01000000,0x2D000000)");

static constexpr int      VPU_NUM_LANES                         = 16;
static constexpr int      VPU_QK8_0                             = 32;
static constexpr int      VPU_BLOCK_BEATS                       = VPU_QK8_0 / VPU_NUM_LANES;
static constexpr int      VPU_RESULT_PACK_LANES                 = 4;
static constexpr int      VPU_PACKED_Q8_MAX_BLOCKS              = 64;
static constexpr int      VPU_DEFAULT_ROWS                      = 256;
static constexpr int      VPU_SAFE_RUNTIME_ROWS                 = 256;
static constexpr int      VPU_DEFAULT_BEATS                     = 128;
static constexpr uint32_t VPU_MODE_PACKED_Q8                    = 0x00000001;
static constexpr uint32_t VPU_MODE_P2_TWO_ROW                   = 0x00000010;
static constexpr uint32_t VPU_MODE_ACT_HELD                     = 0x00000020;  // activation = the Q8 copy SPU holds
static constexpr uint32_t VPU_FP16_ONE                          = 0x00003C00;
static constexpr float    VPU_FP16_MAX_FINITE                   = 65504.0f;
static constexpr uint32_t VPU_CAP_PACKED_Q8                     = 0x00000001;
static constexpr uint32_t VPU_CAP_COMPACT_WEIGHT_LAYOUT         = 0x00000002;
static constexpr uint32_t VPU_CAP_PINGPONG_BANKS                = 0x00000008;
static constexpr uint32_t VPU_CAP_JOB_DESCRIPTOR                = 0x00000010;
static constexpr uint32_t VPU_CAP_SPU_RAW_STREAM                = 0x00000020;
static constexpr uint32_t VPU_CAP_SPU_Q8_SCALE_STREAM           = 0x00000040;
static constexpr uint32_t VPU_CAP_P2_TWO_ROW_TRANSPORT          = 0x00000080;
static constexpr uint32_t SPU_CAP_VPU_RAW_STREAM                = 0x00000100;
static constexpr uint32_t SPU_CAP_VPU_Q8_SCALE_STREAM           = 0x00000200;
static constexpr uint32_t SPU_CAP_VPU_Q8_SCALE_PAIR_STREAM      = 0x00000400;
static constexpr uint32_t SPU_CAP_PARAM_BANK_SPLIT              = 0x00001000;  // idle PARAM bank writable mid-stream
static constexpr uint32_t SPU_CAP_DUAL_WEIGHT_PORT = 0x00002000;  // s01_axi weight port present
static constexpr uint32_t REG_DUAL_P1_EVEN_BEATS   = 0x00000220;
static constexpr uint32_t REG_DUAL_P2_BEATS        = 0x00000224;
static constexpr uint32_t REG_DUAL_P2_REJECTS      = 0x00000228;
static constexpr uint32_t REG_DUAL_COLLISIONS      = 0x0000022C;
static constexpr uint32_t FPGA_REQUIRED_STREAM_PROTOCOL_VERSION = 2;
static constexpr uint32_t FPGA_EXPECTED_BITSTREAM_ID            = 0x56505532U;  // "VPU2"
// "P2" ABI v3:
//   WEIGHT    pair-interleaved beats, index = ((row>>1)*group_beats + beat)*2 + (row&1)
//   SPU_PARAM four {weight_scale_fp16, act_scale_fp16} entries per 128-bit word
//   SPU_OUT   one {q16.16 accum, row_id} per 128-bit row
static constexpr uint32_t FPGA_REQUIRED_P2_STREAM_ABI           = 0x50320003U;
static constexpr uint32_t SPU_STREAM_STATUS_QUIESCENT           = 0x00000010U;
static constexpr uint32_t P2_REQUIRED_SPU_WORD_CAPACITY = (VPU_DEFAULT_ROWS * VPU_PACKED_Q8_MAX_BLOCKS + 3U) / 4U;
// The PL reads only the first 4096 SPU_PARAM words, less than the mapped PARAM window.
static constexpr size_t P2_PIPELINE_PL_SCALE_BYTES = (size_t) P2_REQUIRED_SPU_WORD_CAPACITY * 16U;
static_assert(P2_PIPELINE_PL_SCALE_BYTES <= P2_PIPELINE_SCALE_SLOT_BYTES,
              "P2 pipeline scale source slots must hold the deployed PL parameter capacity");

static constexpr long long FPGA_DEFAULT_DMA_TIMEOUT_US          = 5000000LL;
static constexpr long long FPGA_DEFAULT_IP_TIMEOUT_US           = 5000000LL;
// Per-descriptor ZDMA cap; 512 KiB WEIGHT copies corrupted staging on the board.
static constexpr size_t    FPGA_DEFAULT_ZDMA_MAX_TRANSFER_BYTES = 256U * 1024U;
static_assert(WEIGHT_EVEN_IP_OFF >= WEIGHT_BASE + 0x80000U, "even-pair window overlaps the full WEIGHT layout");
static_assert(WEIGHT_EVEN_IP_OFF + DUAL_WINDOW_BYTES <= WEIGHT_END, "even-pair window exceeds the WEIGHT window");
static_assert(DUAL_WINDOW_BYTES <= FPGA_DEFAULT_ZDMA_MAX_TRANSFER_BYTES, "dual window exceeds one ZDMA descriptor");
static constexpr int       FPGA_DEFAULT_SUMMARY_DETAIL_EVERY    = 16;

typedef uint32_t U32;

struct dma_ctrl {
    U32 ZDMA_ERR_CTRL;
    U32 dmy0[63];
    U32 ZDMA_CH_ISR;
    U32 ZDMA_CH_IMR;
    U32 ZDMA_CH_IEN;
    U32 ZDMA_CH_IDS;
    U32 ZDMA_CH_CTRL0;
    U32 ZDMA_CH_CTRL1;
    U32 ZDMA_CH_FCI;
    U32 ZDMA_CH_STATUS;
    U32 ZDMA_CH_DATA_ATTR;
    U32 ZDMA_CH_DSCR_ATTR;
    U32 ZDMA_CH_SRC_DSCR_WORD0;
    U32 ZDMA_CH_SRC_DSCR_WORD1;
    U32 ZDMA_CH_SRC_DSCR_WORD2;
    U32 ZDMA_CH_SRC_DSCR_WORD3;
    U32 ZDMA_CH_DST_DSCR_WORD0;
    U32 ZDMA_CH_DST_DSCR_WORD1;
    U32 ZDMA_CH_DST_DSCR_WORD2;
    U32 ZDMA_CH_DST_DSCR_WORD3;
    U32 ZDMA_CH_WR_ONLY_WORD0;
    U32 ZDMA_CH_WR_ONLY_WORD1;
    U32 ZDMA_CH_WR_ONLY_WORD2;
    U32 ZDMA_CH_WR_ONLY_WORD3;
    U32 ZDMA_CH_SRC_START_LSB;
    U32 ZDMA_CH_SRC_START_MSB;
    U32 ZDMA_CH_DST_START_LSB;
    U32 ZDMA_CH_DST_START_MSB;
    U32 ZDMA_CH_SRC_CUR_PYLD_LSB;
    U32 ZDMA_CH_SRC_CUR_PYLD_MSB;
    U32 ZDMA_CH_DST_CUR_PYLD_LSB;
    U32 ZDMA_CH_DST_CUR_PYLD_MSB;
    U32 ZDMA_CH_SRC_CUR_DSCR_LSB;
    U32 ZDMA_CH_SRC_CUR_DSCR_MSB;
    U32 ZDMA_CH_DST_CUR_DSCR_LSB;
    U32 ZDMA_CH_DST_CUR_DSCR_MSB;
    U32 ZDMA_CH_TOTAL_BYTE;
    U32 ZDMA_CH_RATE_CTRL;
    U32 ZDMA_CH_IRQ_SRC_ACCT;
    U32 ZDMA_CH_IRQ_DST_ACCT;
    U32 dmy2[26];
    U32 ZDMA_CH_CTRL2;
};

static_assert(offsetof(dma_ctrl, ZDMA_CH_ISR) == 0x100, "unexpected ZDMA_CH_ISR offset");
static_assert(offsetof(dma_ctrl, ZDMA_CH_TOTAL_BYTE) == 0x188, "unexpected ZDMA_CH_TOTAL_BYTE offset");
static_assert(offsetof(dma_ctrl, ZDMA_CH_CTRL2) == 0x200, "unexpected ZDMA_CH_CTRL2 offset");
static_assert(sizeof(dma_ctrl) <= DMA_MMAP_SIZE, "ZDMA register struct exceeds verified UIO page aperture");

static constexpr uint32_t ZDMA_STATUS_STATE_MASK = 0x00000003;
static constexpr uint32_t ZDMA_CTRL2_START       = 0x00000001;
static constexpr uint32_t ZDMA_CTRL2_EN          = 0x00000001;
static constexpr uint32_t ZDMA_ISR_CLEAR_ALL     = 0x00000FFF;
static constexpr uint32_t ZDMA_ISR_DMA_DONE      = 0x00000400;
static constexpr uint32_t ZDMA_ISR_ERROR_MASK    = 0x00000BF9;
static constexpr uint32_t ZDMA_DATA_ATTR_AXCACHE = 0x04C3D30F;
static constexpr uint32_t ZDMA_CTRL0_SIMPLE      = 0x00000080;  // register descriptors, same value as fpga_dma_init()
static constexpr uint32_t ZDMA_CTRL0_CHAIN       = 0x000000C0;  // plus POINT_TYPE: descriptors fetched from DDR
static constexpr uint32_t ZDMA_DSCR_CTRL_STOP    = 0x00000010;  // last source descriptor of a chain

// Linear descriptor as XZDma_LiDscr. Source and destination lists are separate contiguous arrays.
struct zdma_linear_dscr_t {
    uint64_t addr;
    uint32_t size;
    uint32_t ctrl;
};
static_assert(sizeof(zdma_linear_dscr_t) == 16U, "unexpected ZDMA linear descriptor size");
// The lists use the DDR side of the SCRATCH window, which is free: SCRATCH reaches the IP over MMIO only.
static constexpr size_t   ZDMA_CHAIN_MAX     = 4U;
static constexpr uint32_t ZDMA_CHAIN_SRC_OFF = SPU_SCRATCH_BASE;
static constexpr uint32_t ZDMA_CHAIN_DST_OFF = SPU_SCRATCH_BASE + 0x100U;
static_assert(ZDMA_CHAIN_SRC_OFF + ZDMA_CHAIN_MAX * sizeof(zdma_linear_dscr_t) <= ZDMA_CHAIN_DST_OFF,
              "ZDMA descriptor lists overlap");
static_assert((ZDMA_CHAIN_SRC_OFF % 64U) == 0U && (ZDMA_CHAIN_DST_OFF % 64U) == 0U,
              "ZDMA descriptor lists must be 64-byte aligned");
static_assert(ZDMA_CHAIN_SRC_OFF / 4096U ==
                  (ZDMA_CHAIN_DST_OFF + ZDMA_CHAIN_MAX * sizeof(zdma_linear_dscr_t) - 1U) / 4096U,
              "ZDMA descriptor lists must share one 4 KiB page");
static_assert(ZDMA_CHAIN_DST_OFF + ZDMA_CHAIN_MAX * sizeof(zdma_linear_dscr_t) <= SPU_SCRATCH_END,
              "ZDMA descriptor lists exceed the SCRATCH window");

static constexpr size_t  FPGA_P2_PACK_PARALLEL_MIN_BYTES               = 256U * 1024U;

// Fixed host I/O configuration.
static constexpr int P2_PACK_HELPERS   = 3;   // persistent WEIGHT-pack helpers
static constexpr int P2_HOOK_READ_ROWS = 32;  // result rows read per ZDMA poll-hook call
#if defined(__aarch64__)
static constexpr bool k_fpga_pair_mem_ops = true;   // stp WEIGHT pack, ldp result read
#else
static constexpr bool k_fpga_pair_mem_ops = false;  // x86 builds exist only for tests
#endif

// ===== 2. Global state =====

static const int g_log_flush_every            = 256;
static bool      g_p2_init_requested          = false;
static bool      g_summary_detail_after_error = false;

// GGML's block type: an upstream Q8_0 layout change becomes a compile error here.
using block_q8_0_t = block_q8_0;
static_assert(QK8_0 == VPU_QK8_0, "FPGA/GGML Q8_0 block length mismatch");
static_assert(sizeof(block_q8_0_t) == sizeof(ggml_half) + VPU_QK8_0, "FPGA/GGML Q8_0 block size mismatch");
static_assert(offsetof(block_q8_0_t, d) == 0U, "unexpected Q8_0 scale offset");
static_assert(offsetof(block_q8_0_t, qs) == sizeof(ggml_half), "unexpected Q8_0 quant offset");

typedef struct {
    long long prep_us;
    long long dma_act_us;
    long long dma_weight_us;
    long long dma_scale_us;
    long long dma_result_us;
    long long ip_compute_us;
    long long host_result_us;
    long long host_accum_us;
    long long weight_cache_misses;
    long long prep_weight_select_us;
    long long prep_direct_weight_pack_us;
    long long prep_scale_pack_us;
    long long prep_act_pack_us;
    // Monotonic. "late": prep finished after the running job's output was ready; "headroom": before.
    long long scheduler_prepare_overlap_us;
    long long scheduler_prepare_late_us;
    long long scheduler_prepare_headroom_us;
    long long scheduler_output_to_launch_us;
    long long scheduler_retire_to_launch_us;
    long long scheduler_handoffs;
    long long scheduler_prepare_late_jobs;
    long long result_overlap_jobs;
    long long result_overlap_host_us;
    long long p3_jobs;
    long long drain_wait_us;
    long long drain_wait_jobs;
    long long scratch_dma_us;
    long long scratch_bytes;
    long long scratch_mmio_jobs;
    long long scratch_desc;
    long long p3_reject_delta;
    long long p3_mode_switches;
    long long bank_h2ip_us[2];  // ACT + WEIGHT + SCALE
    long long bank_compute_us[2];
    long long bank_ip2host_us[2];
    long long bank_host_read_us[2];
    long long bank_jobs[2];
    long long first_ip_launch_mono_us;
    long long last_ip_output_ready_mono_us;
    size_t    activation_bytes;
    size_t    weight_bytes;
    size_t    scale_bytes;
    size_t    result_bytes;
    long long vpu_runs;
} fpga_stage_totals_t;

enum fpga_slot_state_t : uint32_t {
    FPGA_SLOT_FREE           = 0,
    FPGA_SLOT_CPU_PACKING    = 1,
    FPGA_SLOT_DMA_FILLING    = 2,
    FPGA_SLOT_READY          = 3,
    FPGA_SLOT_COMPUTING      = 4,
    FPGA_SLOT_RESULT_READY   = 5,
    FPGA_SLOT_DMA_DRAINING   = 6,
    FPGA_SLOT_HOST_CONSUMING = 7,
};

// One sealed residency slot: full tensor/tile and ABI identity of the payload.
typedef struct {
    bool                      enabled;
    bool                      building;
    bool                      sealed;
    bool                      poisoned;
    const struct ggml_tensor * tensor;
    const void *              data;
    enum ggml_type            type;
    int64_t                   ne[GGML_MAX_DIMS];
    size_t                    nb[GGML_MAX_DIMS];
    uint32_t                  layout_version;
    int64_t                   row0;
    int                       rows;
    int64_t                   k_block0;
    int                       group_blocks;
    int                       group_beats;
    size_t                    qs_bytes;
    size_t                    scale_bytes;
    size_t                    allocation_bytes;
    uint32_t                  qs_off;
    uint32_t                  scale_off;
    uint32_t                  seal;
    uint64_t                  epoch;
    uint32_t                  stream_protocol;
    uint32_t                  bitstream_id;
    uint32_t                  p2_abi;
    uint64_t                  key_hash;
    size_t                    scale_count;
    uint32_t                  metadata_seal;
    uint64_t                  metadata_validated_epoch;  // set after DDR readback and seal
} fpga_p2_resident_tile_t;

typedef struct {
    int                               bank;
    uint32_t                          job_id;
    uint32_t                          tile_id;
    uint32_t                          tensor_id;
    int64_t                           row0;
    int                               rows;
    int64_t                           k_block0;
    int                               group_blocks;
    int                               group_beats;
    int64_t                           col;
    size_t                            act_bytes;
    size_t                            weight_bytes;
    size_t                            scale_bytes;
    size_t                            spu_result_bytes;
    size_t                            result_bytes;
    uint32_t                          result_values;
    uint32_t                          result_words;
    uint32_t                          scale_words;
    uint32_t                          weight_src_off;
    uint32_t                          scale_src_off;
    bool                              p2_residency_hit;
    uint32_t                          p2_residency_slot;
    uint64_t                          p2_residency_epoch;
    uint32_t                          p2_residency_seal;
    const block_q8_0_t *              act_group;
    const struct ggml_tensor *        src0;
    long long                         dma_act_us;
    long long                         dma_weight_us;
    long long                         dma_scale_us;
    long long                         dma_result_us;
    long long                         ip_compute_us;
    long long                         host_result_us;
    bool                              output_dma_ready;
    bool                              hardware_released;
    bool                              result_consumed;
    long long                         event_prep_begin_us;
    long long                         event_prep_done_us;
    long long                         event_launch_us;
    long long                         event_spu_finality_us;
    long long                         event_retire_us;
    long long                         handoff_prev_output_ready_us;
    long long                         handoff_prev_retire_us;
    uint32_t                          spu_stream_count_before;
    uint32_t                          spu_stream_done_before;
    uint32_t                          spu_stream_out_before;
    uint32_t                          spu_stream_drop_before;
    uint32_t                          spu_stream_error_before;
    bool                              weight_bank_reused;  // valid within one weight-tile column loop
    bool                              weight_prefetched;
    bool                              scale_prefetched;    // SCALE went out in the WEIGHT prefetch chain
    bool                              act_bank_reused;
    bool                              act_held;    // the PL reads the activation from the Q8 copy SPU holds
    bool                              act_staged;  // activation already written to ACT_BASE
    bool                              p3_split_scale;
    size_t                            scratch_bytes;
    const block_q8_0_t *              p3_act_group;
    bool *                            p3_scratch_valid;
    bool     early_loaded;    // loaded and set up during the previous tile's compute: only START is left
    uint32_t early_act_off;   // DDR offset of the ACT staged for the early load, 0 = not staged
    uint32_t result_ddr_off;  // DDR offset of this tile's SPU_OUT copy from SPU_OUT_BASE
    float *  dst_rows;        // decode: dst rows this tile's result goes to; nullptr = the accum buffer (prompt)
} fpga_tile_job_t;

// Next tile's identity and its DDR source slot; no bank or device ownership.
// Helper threads pack disjoint pair ranges of it.
typedef struct {
    bool                  valid;
    bool                  worker_submitted;
    bool                  worker1_submitted;
    uint64_t              generation1;
    size_t                helper1_pair_begin;
    long long             helper1_service_us;
    bool                  worker2_submitted;
    uint64_t              generation2;
    size_t                helper2_pair_begin;
    long long             helper2_service_us;
    int                   helper_count; // 3, or 2 for tiles with fewer than 3 row pairs.
    bool                  consumed;
    uint64_t              generation;
    uint64_t              source_epoch;
    size_t                pair_count;
    size_t                helper_pair_begin;
    size_t                words_per_pair;
    size_t                expected_words;
    size_t                expected_scale_entries;
    long long             helper_service_us;
    fpga_stage_totals_t * totals;
    const void *          weight_data_base;
    volatile uint32_t *   weight_words;
    volatile uint32_t *   scale_words;
    fpga_tile_job_t       job;
} fpga_p2_dma_pipeline_lookahead_t;

typedef struct {
    std::vector<block_q8_0_t> act_blocks_all;
    std::vector<float>        accum;
} fpga_scratch_t;

typedef struct {
    long long fp16_scale_overflows;
    float     max_abs;
    float     max_scale;
    int64_t   first_overflow_col;
    int64_t   first_overflow_block;
    float     first_overflow_abs;
    float     first_overflow_scale;
} fpga_activation_quant_stats_t;

static volatile dma_ctrl * g_dma          = nullptr;
static volatile uint8_t *  g_vpu          = nullptr;
static uint8_t *           g_ddr          = nullptr;
static void *              g_dma_map_base = nullptr;
static void *              g_vpu_map_base = nullptr;
enum class fpga_mapping_kind : uint8_t {
    UNKNOWN = 0,
    UIO_PHYSICAL,
};

static void *                                 g_ddr_map_base           = nullptr;
static size_t                                 g_dma_map_size           = 0;
static size_t                                 g_vpu_map_size           = 0;
static size_t                                 g_ddr_map_size           = 0;
static size_t                                 g_ddr_advertised_size    = 0;
static size_t                                 g_ddr_requested_map_size = DDR_REQUIRED_BYTES;
static std::string                            g_dma_map_source;
static std::string                            g_vpu_map_source;
static std::string                            g_ddr_map_source;
static int                                    g_ddr_lock_fd = -1;
static fpga_mapping_kind                      g_ddr_mapping_kind = fpga_mapping_kind::UNKNOWN;
static pthread_mutex_t                        g_mutex            = PTHREAD_MUTEX_INITIALIZER;

static fpga_scratch_t                         g_scratch;

static long long              g_fpga_start_us = 0;
static long long              g_fpga_count    = 0;
static long long              g_fpga_vpu_runs = 0;
// Hook decisions, reported at exit as FPGA coverage evidence.
static std::atomic<long long> g_matmul_hook_calls{ 0 };
static std::atomic<long long> g_q8_candidate_calls{ 0 };
static std::atomic<long long> g_q8_intentional_cpu_bypass_calls{ 0 };
static std::atomic<long long> g_q8_unavailable_cpu_fallback_calls{ 0 };
static long long              g_reject_count                  = 0;
static long long              g_activation_cache_misses       = 0;
static long long              g_weight_cache_misses           = 0;
static long long              g_weight_pack_us                = 0;
static long long              g_vocab_projection_bypass_count = 0;
static long long              g_vocab_tail_start_us           = 0;  // set at the decode vocab bypass
static long long              g_vocab_tail_us                 = 0;
static long long              g_vocab_tail_tokens             = 0;

static int      g_vpu_max_rows                  = VPU_DEFAULT_ROWS;
static int      g_vpu_max_beats                 = VPU_DEFAULT_BEATS;
static int      g_packed_q8_supported           = 0;
static int      g_packed_q8_max_blocks          = 1;
static int      g_packed_q8_result_words        = VPU_DEFAULT_ROWS;
static bool     g_vpu_pingpong_supported        = false;
static bool     g_vpu_descriptor_supported      = false;
static bool     g_spu_q8_scale_stream_supported = false;
static uint32_t g_p2_stream_abi_signature       = 0;
static uint32_t g_spu_stream_status             = 0;
static uint32_t g_spu_word_capacity             = 0;
static bool     g_fpga_init_complete            = false;  // set after mapping, admission and self-tests
static int      g_committed_stream_mode         = -1;
static bool     g_pingpong_scheduler_enabled    = false;
static uint64_t g_p2_act_bank_reused_jobs       = 0;
static uint64_t g_p2_act_bank_avoided_bytes     = 0;
static const int g_summary_detail_every         = FPGA_DEFAULT_SUMMARY_DETAIL_EVERY;
static long long g_summary_detail_decode_tokens = 0;
static uint32_t g_next_job_id                   = 1;

static bool              g_cleanup_done                               = false;
static bool              g_p2_weight_residency_requested              = false;
static bool              g_p2_weight_residency_enabled                = false;
static long long         g_p2_weight_residency_budget_mb              = 0;
static uint64_t          g_p2_weight_residency_epoch                  = 0;
static std::array<fpga_p2_resident_tile_t, P2_WEIGHT_RESIDENCY_SLOT_CAPACITY> g_p2_resident_tiles = {};
static std::array<uint32_t, P2_WEIGHT_RESIDENCY_INDEX_BUCKETS> g_p2_residency_index = {};
static size_t            g_p2_resident_tile_count                     = 0;
static size_t            g_p2_residency_next_slot                     = 0;
static uint32_t          g_p2_residency_next_off                      = WEIGHT_CACHE_BASE;
// Tensors whose tiles were already offered to the residency builder in this epoch.
static std::vector<const struct ggml_tensor *> g_p2_residency_scanned = {};
static bool              g_p2_residency_build_stopped                 = false;  // set by a readback mismatch
static uint32_t          g_p2_residency_marked_end                    = WEIGHT_CACHE_BASE;
// Normal-RAM build buffers: one full tile (256 rows x 64 blocks), reused for every build.
alignas(64) static uint8_t g_p2_residency_build_weight[P2_PIPELINE_WEIGHT_SLOT_BYTES];
alignas(64) static uint8_t g_p2_residency_build_scale[P3_BANK_BYTES];
static long long         g_p2_residency_graph_builds_start            = 0;
static long long         g_p2_residency_graph_build_us_start          = 0;
static long long         g_p2_residency_decode_builds                 = 0;
static long long         g_p2_residency_decode_build_us               = 0;
static long long         g_p2_residency_builds                        = 0;
static long long         g_p2_residency_hits                          = 0;
static long long         g_p2_residency_misses                        = 0;
static long long         g_p2_residency_build_failures                = 0;
static long long         g_p2_residency_logical_bytes                 = 0;
static long long         g_p2_residency_miss_alignment                = 0;
static long long         g_p2_residency_miss_shape                    = 0;
static long long         g_p2_residency_miss_collision                = 0;
static long long         g_p2_residency_miss_poison                   = 0;
static long long         g_p2_residency_miss_stale                    = 0;
static long long         g_p2_residency_miss_mismatch                 = 0;
static long long         g_p2_residency_miss_capacity                 = 0;
static long long         g_p2_residency_miss_quiescence               = 0;
static long long         g_p2_residency_miss_range                    = 0;
static long long         g_p2_residency_miss_verify                   = 0;
static long long         g_p2_residency_probe_count                   = 0;
static long long         g_p2_residency_probe_exhausted               = 0;
static long long         g_p2_residency_host_metadata_hits            = 0;
static long long         g_p2_residency_host_metadata_invalidations   = 0;
static long long         g_p2_residency_build_us                      = 0;
static long long         g_p2_residency_select_us                     = 0;
static long long         g_p2_residency_metadata_validate_us          = 0;
static long long         g_p2_residency_resident_param_us             = 0;
static long long         g_p2_residency_direct_weight_pack_us         = 0;
static uint64_t          g_p2_residency_direct_weight_pack_bytes      = 0;
static int               g_p2_pack_workers_active                     = 2;
static long long         g_p2_pack_parallel_jobs                      = 0;
static long long g_p2_first_tile_4way_jobs = 0;
static uint64_t          g_p2_pack_parallel_bytes                     = 0;
static long long         g_p2_pack_serial_threshold_skips             = 0;
static long long         g_p2_pack_main_us                            = 0;
static long long         g_p2_pack_helper_service_us                  = 0;
static long long         g_p2_pack_caller_wait_us                     = 0;
static long long         g_p2_pack_fused_jobs                         = 0;
static long long         g_p2_pack_fused_us                           = 0;
static long long         g_p2_pack_fused_scale_entries                = 0;
static bool              g_p2_pack_dma_pipeline_enabled               = false;
static long long         g_p2_pack_dma_pipeline_eligible_jobs         = 0;
static long long         g_p2_pack_dma_pipeline_consumed_jobs         = 0;
static long long         g_p2_pack_dma_pipeline_helper_us             = 0;
static long long         g_p2_pack_dma_pipeline_helper_wait_us        = 0;
static long long         g_p2_pack_dma_pipeline_rejected_jobs         = 0;
static long long         g_p2_pack_dma_pipeline_helper_publication_lead_us = 0;
static long long         g_p2_pack_dma_pipeline_helper_early_completions   = 0;
enum fpga_pack_detail_field {
    PACK_TOTAL, PACK_SERIAL, PACK_DISPATCH, PACK_MAIN, PACK_FENCE, PACK_WAIT,
    PACK_HELPER, PACK_SERIAL_JOBS, PACK_PARALLEL_JOBS,
    PACK_RESERVE_LOCK, PACK_RESERVE_BODY, PACK_RESERVE_UNLOCK,
    PACK_SUBMIT_LOCK, PACK_SUBMIT_BODY, PACK_SUBMIT_SIGNAL, PACK_SUBMIT_UNLOCK, PACK_DETAIL_COUNT
};
// Caller-owned counters; helper service is overlapping, not an additive phase.
static std::array<long long, PACK_DETAIL_COUNT> g_pack_detail = {};
static std::array<long long, PACK_DETAIL_COUNT> g_pack_detail_snapshot = {};
static std::array<long long, PACK_DETAIL_COUNT> g_pack_detail_decode = {};

// Spin-then-block handshake. A helper polls for its next task and the scheduler polls for a
// helper result before falling back to the condition variable. The mutex-protected fields stay
// the source of truth; the atomics below only let each side skip the sleep.
static constexpr long long P2_HELPER_SPIN_US   = 100;
static constexpr long long P2_FINALIZE_SPIN_US = 400;

static inline void fpga_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

// A prevalidated, disjoint WEIGHT (and optional SCALE) range in DDR. The caller starts
// DMA only after it sees completion for the matching generation.
typedef struct {
    const struct ggml_tensor * src0;
    const void *               weight_data_base;
    int64_t                    row0;
    int64_t                    k_block0;
    int                        rows;
    int                        group_blocks;
    int                        group_beats;
    size_t                     pair_begin;
    size_t                     pair_end;
    volatile uint32_t *        dst_words;
    size_t                     expected_words;
    uint64_t                   generation;
    const void *               activation_data_base = nullptr;
    volatile uint32_t *        scale_words = nullptr;
    size_t                     expected_scale_entries = 0;
    bool                       fused_scale = false;
    bool                       p3_scale = false;
    volatile uint16_t *        p3_scale_halves = nullptr;
} fpga_p2_pack_worker_task_t;

typedef struct {
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t task_cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    pthread_t thread = {};
    fpga_p2_pack_worker_task_t task = {};
    bool created = false;
    bool stop_requested = false;
    bool task_pending = false;
    bool busy = false;
    uint64_t next_generation = 0;
    uint64_t completed_generation = 0;
    bool completed_success = false;
    size_t completed_words = 0;
    size_t completed_scale_entries = 0;
    long long completed_service_us = 0;
    long long completed_mono_us = 0;
    std::atomic<bool>      task_hint{ false };  // set true after unlock in submit; cleared under mutex
    std::atomic<uint64_t>  done_hint{ 0 };      // stored after unlock when a result is published
    std::atomic<long long> spin_takes{ 0 };     // tasks taken without sleeping
    std::atomic<long long> sleep_takes{ 0 };    // tasks taken after pthread_cond_wait
} fpga_p2_pack_worker_state_t;
static fpga_p2_pack_worker_state_t g_p2_pack_workers[3] = {};
static long long         g_p2_residency_avoided_cpu_pack_bytes        = 0;
static const int         g_runtime_max_rows                           = VPU_SAFE_RUNTIME_ROWS;
static const int64_t     g_vocab_projection_min_n                     = 65536;
static const long long   g_dma_timeout_us                             = FPGA_DEFAULT_DMA_TIMEOUT_US;
static const long long   g_ip_timeout_us                              = FPGA_DEFAULT_IP_TIMEOUT_US;
static const size_t      g_zdma_max_transfer_bytes                    = FPGA_DEFAULT_ZDMA_MAX_TRANSFER_BYTES;
static long long         g_pl_scale_stream_drops                      = 0;
static long long         g_pl_scale_stream_errors                     = 0;
static long long         g_activation_scale_fp16_overflows            = 0;

typedef struct {
    uint32_t  status;
    uint32_t  isr;
    uint32_t  ctrl2;
    long long polls;
    bool      saw_enabled;
} zdma_completion_info_t;

typedef bool (*fpga_dma_poll_hook_fn)(void * context, long long elapsed_us);

typedef struct {
    fpga_dma_poll_hook_fn fn;
    void *                 context;
} fpga_dma_poll_hook_t;

static uint32_t  g_stream_protocol_version = 0;
static uint32_t  g_bitstream_id            = 0;

static long long g_p2_weight_prefetch_jobs          = 0;
static long long g_p2_weight_prefetch_consumed      = 0;
static uint64_t  g_p2_weight_prefetch_bytes         = 0;
static long long g_p2_weight_prefetch_dma_us        = 0;
static long long g_p2_weight_prefetch_skip_geometry = 0;
static long long g_p2_weight_prefetch_restarts      = 0;
static long long g_p2_weight_prefetch_hook_reads    = 0;
static long long g_p2_weight_prefetch_late_reads    = 0;
static long long g_p2_weight_prefetch_partial_reads = 0;
static long long g_zdma_lean_setup_desc             = 0;
static bool      g_zdma_chain_enabled               = false;  // set by fpga_dma_chain_self_test()
static bool      g_zdma_chain_scale                 = false;
static volatile dma_ctrl * g_dma1                = nullptr;
static int                 g_dma1_fd             = -1;
static bool                g_dual_weight_enabled = false;
static uint32_t            g_dual_hw_base[4]     = {};   // 0x220..0x22C after init
static uint32_t            g_dual_hw_final[4]    = {};   // 0x220..0x22C read in cleanup, before unmap
static bool                g_dual_was_enabled    = false;
static long long           g_dual_transfers = 0, g_dual_ch1_tail_us = 0;
static uint64_t            g_dual_even_bytes = 0, g_dual_odd_bytes = 0;
static long long g_zdma_chain_jobs                  = 0;
static long long g_zdma_chain_segments              = 0;
static long long g_zdma_chain_scale_prefetched      = 0;
static long long g_zdma_chain_scale_consumed        = 0;
static uint64_t  g_zdma_chain_bytes                 = 0;
static long long g_zdma_chain_total_byte_errors     = 0;
static bool      g_p2_cycle_phases_enabled          = false;
static long long g_p2_cycle_count                   = 0;
enum { P2HW_ADMIT, P2HW_STAGE_ACT, P2HW_COUNT };
enum { P2CP_PRE, P2CP_DRAIN, P2CP_RELEASE, P2CP_ACT, P2CP_SUBMIT, P2CP_ADMIT, P2CP_PREFETCH, P2CP_TAIL, P2CP_TOTAL, P2CP_COUNT };
static long long g_p2_cycle_us[P2CP_COUNT]             = {};
static long long g_p2_pack_offload_jobs                = 0;
static long long g_p2_pack_offload_helper_us[3]        = {};
static uint64_t  g_p2_pack_offload_helper_bytes[3]     = {};
static long long g_p2_pack_offload_finalize_wait_us    = 0;
static long long g_p2_wait_spin_hits = 0;  // pack_worker_wait returned without sleeping
static long long g_p2_wait_sleeps    = 0;
static bool      g_p3_matmul_active                    = false;
static bool      g_act_held                            = false;  // src1 of the running matmul is held as Q8 in the PL
static long long g_act_held_jobs                       = 0;
static long long g_p3_mode_switches                    = 0;
static long long g_p3_graph_mode_switches_start        = 0;

static int       g_current_seq_pos        = 0;
static long long g_attention_bypass_count = 0;

enum fpga_bottleneck_category_t : int {
    FPGA_BOTTLENECK_ATTN = 0,
    FPGA_BOTTLENECK_FFN_GATE,
    FPGA_BOTTLENECK_FFN_UP,
    FPGA_BOTTLENECK_FFN_DOWN,
    FPGA_BOTTLENECK_OTHER,
    FPGA_BOTTLENECK_CATEGORY_COUNT,
};

typedef struct {
    bool      active;
    int       graph_seq;
    int64_t   first_m;
    long long start_mono_us;
    long long last_update_mono_us;
    long long first_ip_launch_mono_us;
    long long last_ip_output_ready_mono_us;
    long long matmuls;
    long long vpu_runs;
    long long prep_us;
    long long prep_weight_select_us;
    long long prep_direct_weight_pack_us;
    long long prep_scale_pack_us;
    long long prep_act_pack_us;
    long long matmul_wall_us;
    long long act_dma_us;
    long long weight_dma_us;
    long long scale_dma_us;
    long long ip_compute_us;
    long long ip2host_dma_us;
    long long host_read_us;
    long long host_accum_us;
    long long scheduler_prepare_overlap_us;
    long long scheduler_prepare_late_us;
    long long scheduler_prepare_headroom_us;
    long long scheduler_output_to_launch_us;
    long long scheduler_retire_to_launch_us;
    long long scheduler_handoffs;
    long long scheduler_prepare_late_jobs;
    long long result_overlap_jobs;
    long long result_overlap_host_us;
    long long p3_jobs;
    long long drain_wait_us;
    long long drain_wait_jobs;
    long long scratch_dma_us;
    long long scratch_bytes;
    long long scratch_mmio_jobs;
    long long scratch_desc;
    long long p3_reject_delta;
    long long p3_mode_switches;

    long long zdma_descriptors;
    long long zdma_polls;
    long long zdma_zero_poll_descriptors;
    long long zdma_saw_enabled_descriptors;
    long long zdma_elapsed_us;
    size_t    zdma_bytes;
    long long zdma_act_descriptors;
    long long zdma_weight_descriptors;
    long long zdma_scale_descriptors;
    long long zdma_result_descriptors;
    long long zdma_other_descriptors;
    long long category_matmuls[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long category_runs[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long category_wall_us[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long category_prep_us[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long category_compute_us[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long category_dma_us[FPGA_BOTTLENECK_CATEGORY_COUNT];
    long long bank_h2ip_us[2];
    long long bank_compute_us[2];
    long long bank_ip2host_us[2];
    long long bank_host_read_us[2];
    long long bank_jobs[2];
    size_t    activation_bytes;
    size_t    weight_bytes;
    size_t    scale_bytes;
    size_t    result_bytes;
} fpga_token_timing_t;

static fpga_token_timing_t g_token_timing = {};
struct fpga_zdma_split_t {
    long long desc = 0, bytes = 0, setup_us = 0, wait_us = 0;
    long long hook_us = 0, hook_calls = 0, done_after_hook = 0, polls = 0;
};
static std::array<fpga_zdma_split_t, 5> g_zdma_split = {};
// Early load, per decode graph and for the whole run; measured with it on and off.
struct fpga_early_stats_t {
    long long early = 0, first = 0, geometry = 0, other = 0;  // tiles: new order, or old order by reason
    long long load_to_start_us = 0;                           // end of Y's load -> START Y
    long long gap_us = 0;                                     // end of Y's load -> call of the next load
    long long late = 0, late_us = 0;                          // loads that ended before Y was set up
    long long act_early = 0;                                  // ACTs carried by the load chain
    long long copy_us = 0;                                    // channel-2 result copies, start -> seen done
    long long next_loaded = 0, next_used = 0;                 // first tiles loaded by the matmul before, and used
    long long next_skip = 0, next_mismatch = 0;               // not resident; not the tile that came next
    long long next_wait_us = 0;                               // rest of that load after X's result was read
};
static fpga_early_stats_t g_early_graph = {};
static fpga_early_stats_t g_early_total = {};
// Exported to llama_perf_sampler_print(); single-token decode only, never prefill.
static fpga_perf_decode_data g_fpga_perf_decode = {};

struct fpga_p2_descriptor_words_t {
    uint32_t bank;
    uint32_t bank_stat;
    uint32_t job_id;
    uint32_t slot_state;
    uint32_t tensor_id;
    uint32_t row0;
    uint32_t k_block0;
    uint32_t group_blocks;
    uint32_t token_id;
    uint32_t desc_flags;
};

// Four {weight_scale_fp16[31:16], activation_scale_fp16[15:0]} entries per 128-bit SPU_PARAM word.
typedef struct {
    size_t entries;
    size_t words;
    size_t bytes;
    size_t tail_entries;
} fpga_p2_scale_shape_t;

struct fpga_stream_mode_report_t {
    bool recorded = false;
    uint32_t status = 0;
};

typedef struct {
    uintptr_t begin;
    uintptr_t end;
    size_t    bytes;
} fpga_tensor_access_range_t;

// WEIGHT_BASE payload reused across one tile's prompt columns; ACT/PARAM stay per job.
struct fpga_prompt_weight_staging_t {
    bool valid = false;
    const ggml_tensor * src0 = nullptr;
    const void * data = nullptr;
    const void * ddr = nullptr;
    int64_t row0 = 0;
    int64_t k_block0 = 0;
    int rows = 0;
    int group_blocks = 0;
    size_t bytes = 0;
    uint64_t epoch = 0;
    uint32_t weight_off = WEIGHT_BASE;
    uint32_t scale_off = SPU_PARAM_BASE;
};

typedef struct {
    fpga_tile_job_t *     job;              // drained and released, awaiting read; nullptr if none
    std::vector<float> *  accum;
    fpga_stage_totals_t * totals;
    bool                  done;
    bool                  ok;
    bool                  started  = false; // check passed and chunked reading began
    int                   next_row = 0;
    long long             read_us  = 0;
    // Scheduler work run in P2HW_* order: ADMIT before the result read, the rest after it.
    bool (*host_work)(void * context, int step) = nullptr;
    void *                host_context = nullptr;
    int                   host_step    = 0;
} fpga_p2_prefetch_read_ctx_t;

static void fpga_log_line(bool enabled, const char * tag, bool force_flush, const char * fmt, ...);
static fpga_bottleneck_category_t fpga_bottleneck_category(const char * tensor_name);
static void fpga_token_timing_reset(void);
static bool fpga_token_timing_emit(int next_graph_seq, int64_t ubatch_tokens, const char * reason,
                                   long long end_mono_us, bool force_flush = false);
static bool fpga_token_timing_emit_final(long long end_mono_us);
static void fpga_token_timing_begin(int graph_seq, int64_t m);
static void fpga_token_timing_accumulate(const fpga_stage_totals_t & totals, long long matmul_wall_us,
                                         const char * tensor_name);
static bool fpga_p2_scale_layout_case(int rows, int group_blocks);
static bool fpga_p2_scale_layout_self_test(void);
static bool fpga_i8x16_le_pack_self_test(void);
static bool fpga_weight_layout_host_self_test(void);
static void fpga_ddr_staging_readback_commit(uint32_t off, size_t bytes);
static void zdma_format_error_mask(uint32_t isr, char * out, size_t out_size);
static void zdma_dump(const char * tag);
static bool fpga_dma_copy(uint64_t src_phys, uint64_t dst_phys, size_t bytes, const char * tag,
                          const fpga_dma_poll_hook_t * poll_hook = nullptr);
static void fpga_p2_residency_log(const char * event, const char * fmt, ...);

static bool fpga_prepare_q8_tile_job(fpga_tile_job_t &                 job,
                                     const struct ggml_tensor *        src0,
                                     const void *                      weight_data_base,
                                     const block_q8_0_t *              act_group,
                                     int64_t                           row0,
                                     int                               rows,
                                     int64_t                           k_block0,
                                     int                               group_blocks,
                                     int64_t                           col,
                                     uint32_t                          tile_id,
                                     int                               bank,
                                     fpga_stage_totals_t *             totals,
                                     fpga_prompt_weight_staging_t *    staging = nullptr,
                                     uint32_t                          weight_stage_off = WEIGHT_BASE,
                                     uint32_t                          scale_stage_off = SPU_PARAM_BASE);

static bool fpga_p2_dma_pipeline_admit(fpga_p2_dma_pipeline_lookahead_t & lookahead,
                                       const struct ggml_tensor *         src0,
                                       const void *                       weight_data_base,
                                       const block_q8_0_t *               act_group,
                                       int64_t                            row0,
                                       int                                rows,
                                       int64_t                            k_block0,
                                       int                                group_blocks,
                                       int64_t                            col,
                                       uint32_t                           tile_id,
                                       int                                bank,
                                       fpga_stage_totals_t *              totals,
                                       uint32_t                           weight_src_off,
                                       uint32_t                           scale_src_off);

static bool fpga_p2_dma_pipeline_consume(fpga_p2_dma_pipeline_lookahead_t & lookahead,
                                         fpga_tile_job_t &                   job,
                                         fpga_stage_totals_t *                totals,
                                         const struct ggml_tensor *             expected_src0,
                                         const void *                           expected_weight_data_base,
                                         int64_t                                expected_row0,
                                         int                                      expected_rows,
                                         int64_t                                expected_k_block0,
                                         int                                      expected_group_blocks,
                                         int64_t                                expected_col,
                                         uint32_t                               expected_tile_id);

static bool fpga_p2_dma_pipeline_finalize(fpga_p2_dma_pipeline_lookahead_t & lookahead);

static inline uint32_t vpu_rd32(uint32_t off);

static uint32_t fpga_p2_residency_lookup(const struct ggml_tensor * src0,
                                         int64_t                    row0,
                                         int                        rows,
                                         int64_t                    k_block0,
                                         int                        group_blocks,
                                         int                        group_beats);

static bool fpga_p2_residency_job_still_valid(const fpga_tile_job_t & job);

static bool fpga_p2_residency_identity_matches(const fpga_p2_resident_tile_t & tile,
                                               const struct ggml_tensor *      src0,
                                               int64_t                         row0,
                                               int                             rows,
                                               int64_t                         k_block0,
                                               int                             group_blocks,
                                               int                             group_beats,
                                               size_t                          qs_bytes,
                                               size_t                          scale_bytes);

static void fpga_p2_residency_poison_slot(uint32_t slot, const char * reason);

static bool fpga_p2_residency_host_metadata_shape_valid(const fpga_p2_resident_tile_t & tile);

static fpga_pack_breakdown_log_t fpga_pack_detail_record(
        const std::array<long long, PACK_DETAIL_COUNT> & d);


// ===== 3. Utilities: time, logging, fatal errors =====

// Durations and timeouts use the monotonic clock; wall time can step under NTP.
static long long monotonic_now_us(void) {
    struct timespec ts = {};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (long long) ts.tv_sec * 1000000LL + (long long) ts.tv_nsec / 1000LL;
}

static long long now_us(void) {
    return monotonic_now_us();
}

static void fpga_fatal(const char * fmt, ...) {
    g_committed_stream_mode = -1;
    FILE * fp = fpga_log_fp();
    fprintf(fp, "[ERROR] ");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(fp, fmt, ap);
    va_end(ap);
    fprintf(fp, "\n");
    fflush(fp);

    fprintf(stderr, "[ERROR] ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    g_summary_detail_after_error = true;
    if (g_token_timing.active) {
        fpga_token_timing_emit(g_token_timing.graph_seq, 0, "error", monotonic_now_us());
    }
    fpga_dma_profile_log_config();
    fpga_log_startup_begin();
    fflush(fpga_log_fp());
    if (g_p2_init_requested) {
        fprintf(stderr, "[P2_INIT] version=%s phase=failure reason=fpga_fatal\n", FPGA_HOST_TRACE_VERSION);
        fflush(stderr);
    }
    abort();
}

static inline void mmio_fence(void) {
#if defined(__aarch64__) || defined(__arm__)
    // DSB SY: posted device writes must complete before the next MMIO poll.
    __asm__ __volatile__("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static size_t align_up_size(size_t value, size_t alignment) {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

static bool range_fits(uint32_t off, size_t bytes, uint32_t begin, uint32_t end) {
    return bytes > 0 && off >= begin && off < end && bytes <= (size_t) (end - off);
}

static const char * tensor_name_or_unknown(const struct ggml_tensor * tensor) {
    return (tensor && tensor->name[0] != '\0') ? tensor->name : "?";
}

static int infer_layer_id_from_name(const char * name, int fallback) {
    if (!name || name[0] == '\0') {
        return fallback;
    }

    int layer = -1;
    if (sscanf(name, "blk.%d.", &layer) == 1 || sscanf(name, "layers.%d.", &layer) == 1 ||
        sscanf(name, "model.layers.%d.", &layer) == 1) {
        return layer;
    }
    return fallback;
}

static bool read_text_file(const std::string & path, std::string * out) {
    FILE * fp = fopen(path.c_str(), "r");
    if (!fp) {
        return false;
    }
    char buf[256];
    if (!fgets(buf, sizeof(buf), fp)) {
        fclose(fp);
        return false;
    }
    fclose(fp);
    *out = buf;
    while (!out->empty() && (out->back() == '\n' || out->back() == '\r' || out->back() == ' ' || out->back() == '\t')) {
        out->pop_back();
    }
    return true;
}

static bool checked_size_add(size_t lhs, size_t rhs, size_t * out) {
    if (lhs > std::numeric_limits<size_t>::max() - rhs) {
        return false;
    }
    *out = lhs + rhs;
    return true;
}

static bool checked_size_mul(size_t lhs, size_t rhs, size_t * out) {
    if (lhs != 0U && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    *out = lhs * rhs;
    return true;
}

// Logs every FPGA_* variable that no part of the host reads.
static void fpga_report_ignored_env() {
    static const char * const kept[] = {
        "FPGA_P2_RESIDENCY_MB", "FPGA_P2_CYCLE_PHASES", "FPGA_VPU_UIO", "FPGA_DDR_UIO",
        "FPGA_DMA_UIO",         "FPGA_DMA_PROFILE",     "FPGA_TEARDOWN_TRACE",
        "FPGA_BW_REPORT",       "FPGA_DUAL_WEIGHT",     "FPGA_EARLY_LOAD",
        "FPGA_NEXT_LOAD",       "FPGA_SPU_HOLD",
    };
    for (char ** entry = environ; entry && *entry; ++entry) {
        if (strncmp(*entry, "FPGA_", 5) != 0) {
            continue;
        }
        const char * const equals = strchr(*entry, '=');
        const std::string  name   = equals ? std::string(*entry, (size_t) (equals - *entry)) : std::string(*entry);
        bool               honoured = false;
        for (const char * keep : kept) {
            honoured = honoured || name == keep;
        }
        if (!honoured) {
            LOGI("FPGA_ENV_IGNORED name=%s", name.c_str());
        }
    }
}

static void fpga_log_line(bool enabled, const char * tag, bool force_flush, const char * fmt, ...) {
    if (!enabled) {
        return;
    }
    if (tag && strcmp(tag, "ERROR") == 0) {
        g_summary_detail_after_error = true;
    }
    va_list ap;
    va_start(ap, fmt);
    fpga_log_vline(tag, force_flush, fmt, ap);
    va_end(ap);
}

// ===== 4. UIO mapping (ddr_high, VPU, ZDMA) =====

static const char * fpga_mapping_kind_name(fpga_mapping_kind kind) {
    switch (kind) {
        case fpga_mapping_kind::UIO_PHYSICAL:
            return "uio_physical";
        default:
            return "unknown";
    }
}

static inline bool dma_is_mapped(void) {
    return g_dma != nullptr && g_dma_map_base != nullptr && g_dma_map_base != MAP_FAILED;
}

static inline bool vpu_is_mapped(void) {
    return g_vpu != nullptr && g_vpu_map_base != nullptr && g_vpu_map_base != MAP_FAILED;
}

static inline bool ddr_is_mapped(void) {
    return g_ddr != nullptr && g_ddr_map_base != nullptr && g_ddr_map_base != MAP_FAILED;
}

static bool ddr_range_fits(uint32_t off, size_t bytes) {
    if (!ddr_is_mapped() || bytes == 0U) {
        return false;
    }
    const size_t offset = (size_t) off;
    return offset <= g_ddr_map_size && bytes <= g_ddr_map_size - offset;
}

static uint8_t * ddr_ptr(uint32_t off, size_t bytes) {
    if (!ddr_range_fits(off, bytes)) {
        fpga_fatal("DDR mapped range overflow off=0x%08x bytes=%zu mapped_size=0x%zx", off, bytes, g_ddr_map_size);
    }
    return g_ddr + off;
}

static volatile uint32_t * ddr_checked_u32_ptr(uint32_t off, size_t bytes) {
    if (off == 0U || bytes == 0U || (off & 0x3U) != 0U || (bytes & 0x3U) != 0U || !ddr_range_fits(off, bytes)) {
        fpga_fatal("DDR u32 pointer precondition failed off=0x%08x bytes=%zu mapped_size=0x%zx", off, bytes,
                   g_ddr_map_size);
    }
    uint8_t * const raw = ddr_ptr(off, bytes);
    if ((reinterpret_cast<uintptr_t>(raw) % alignof(uint32_t)) != 0U) {
        fpga_fatal("DDR u32 pointer alignment failed off=0x%08x bytes=%zu address=%p alignment=%zu", off, bytes,
                   (void *) raw, alignof(uint32_t));
    }
    return reinterpret_cast<volatile uint32_t *>(raw);
}

static inline uint32_t ddr_pack_i8x4_le(const int8_t * lanes) {
    const uint8_t b0 = (uint8_t) lanes[0];
    const uint8_t b1 = (uint8_t) lanes[1];
    const uint8_t b2 = (uint8_t) lanes[2];
    const uint8_t b3 = (uint8_t) lanes[3];
    return ((uint32_t) b0) | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24);
}

static inline void ddr_store_i8x16_words(volatile uint32_t * dst, const int8_t * lanes) {
    for (int w = 0; w < 4; ++w) {
        dst[w] = ddr_pack_i8x4_le(lanes + 4 * w);
    }
}

static void ddr_write_i8x16(uint32_t off, const int8_t * lanes) {
    if ((off & 0x3U) != 0) {
        fpga_fatal("DDR i8x16 write requires 32-bit alignment off=0x%08x", off);
    }
    volatile uint32_t * dst = (volatile uint32_t *) ddr_ptr(off, 16U);
    ddr_store_i8x16_words(dst, lanes);
}

static bool fpga_ddr_iomem_preflight(void) {
    FILE * fp = fopen("/proc/iomem", "r");
    if (!fp) {
        LOGE("cannot open /proc/iomem for DDR ownership preflight errno=%d (%s)", errno, strerror(errno));
        return false;
    }

    const uint64_t requested_begin = DDR_BASE_PHYS;
    const uint64_t requested_end   = DDR_END_EXCLUSIVE;
    char           line[512]       = {};
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long begin         = 0ULL;
        unsigned long long end_inclusive = 0ULL;
        char               owner[256]    = {};
        if (sscanf(line, " %llx-%llx : %255[^\n]", &begin, &end_inclusive, owner) != 3) {
            continue;
        }

        if (strstr(owner, "System RAM") == nullptr) {
            continue;
        }

        const uint64_t ram_begin = (uint64_t) begin;
        const uint64_t ram_end   = end_inclusive == ULLONG_MAX ? UINT64_MAX : (uint64_t) end_inclusive + 1ULL;
        const bool     overlaps  = requested_begin < ram_end && ram_begin < requested_end;
        if (overlaps) {
            fclose(fp);
            LOGE(
                "unsafe FPGA DDR carveout overlaps Linux System RAM: "
                "fpga=[0x%llx,0x%llx) system_ram=[0x%llx,0x%llx); "
                "fix the boot-time device tree or mem= limit before running",
                (unsigned long long) requested_begin, (unsigned long long) requested_end,
                (unsigned long long) ram_begin, (unsigned long long) ram_end);
            return false;
        }
    }

    fclose(fp);
    return true;
}

static bool read_uio_map0_u64(const std::string & uio, const char * field, unsigned long long * value) {
    std::string text;
    if (!read_text_file("/sys/class/uio/" + uio + "/maps/map0/" + field, &text)) {
        return false;
    }
    char * end = nullptr;
    errno      = 0;
    *value     = strtoull(text.c_str(), &end, 0);
    return errno == 0 && end != text.c_str();
}

static bool parse_uio_map_size(const std::string & uio, size_t * map_size) {
    unsigned long long v = 0;
    if (!read_uio_map0_u64(uio, "size", &v) || v == 0ULL) {
        return false;
    }
    *map_size = (size_t) v;
    return true;
}

static bool parse_uio_map_addr(const std::string & uio, uint64_t * map_addr) {
    unsigned long long v = 0;
    if (!read_uio_map0_u64(uio, "addr", &v)) {
        return false;
    }
    *map_addr = (uint64_t) v;
    return true;
}

static bool parse_uio_map_offset(const std::string & uio, uint64_t * map_offset) {
    unsigned long long v = 0;
    if (!read_uio_map0_u64(uio, "offset", &v)) {
        return false;
    }
    *map_offset = (uint64_t) v;
    return true;
}

static bool uio_name_from_dev_path(const std::string & dev_path, std::string * uio_name) {
    const size_t      slash = dev_path.find_last_of('/');
    const std::string base  = slash == std::string::npos ? dev_path : dev_path.substr(slash + 1);
    if (base.compare(0, 3, "uio") != 0) {
        return false;
    }
    *uio_name = base;
    return true;
}

static bool find_uio_device(const char * wanted_name, std::string * dev_path, size_t * map_size) {
    DIR * dir = opendir("/sys/class/uio");
    if (!dir) {
        return false;
    }

    bool            found = false;
    struct dirent * ent   = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        if (ent->d_name[0] == '.') {
            continue;
        }

        const std::string uio = ent->d_name;
        std::string       name;
        if (!read_text_file("/sys/class/uio/" + uio + "/name", &name)) {
            continue;
        }
        if (name != wanted_name) {
            continue;
        }

        size_t parsed = 0;
        if (!parse_uio_map_size(uio, &parsed)) {
            continue;
        }

        *dev_path = "/dev/" + uio;
        *map_size = parsed;
        found     = true;
        break;
    }

    closedir(dir);
    return found;
}

static bool find_uio_device_by_addr(uint64_t      wanted_addr,
                                    const char *  wanted_name,
                                    std::string * dev_path,
                                    size_t *      map_size,
                                    std::string * resolved_name) {
    DIR * dir = opendir("/sys/class/uio");
    if (!dir) {
        return false;
    }

    bool            found = false;
    struct dirent * ent   = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        if (ent->d_name[0] == '.') {
            continue;
        }

        const std::string uio  = ent->d_name;
        uint64_t          addr = 0;
        size_t            size = 0;
        if (!parse_uio_map_addr(uio, &addr) || !parse_uio_map_size(uio, &size)) {
            continue;
        }
        if (addr != wanted_addr) {
            continue;
        }

        if (!read_text_file("/sys/class/uio/" + uio + "/name", resolved_name) ||
            *resolved_name != wanted_name) {
            continue;
        }
        *dev_path = "/dev/" + uio;
        *map_size = size;
        found = true;
        break;
    }

    closedir(dir);
    return found;
}

static bool find_uio_device_from_ref(const char *  ref,
                                     std::string * dev_path,
                                     size_t *      map_size,
                                     std::string * resolved_name) {
    if (!ref || ref[0] == '\0') {
        return false;
    }

    std::string text(ref);
    std::string uio;
    if (text.compare(0, 8, "/dev/uio") == 0) {
        const size_t slash = text.find_last_of('/');
        uio                = slash == std::string::npos ? text : text.substr(slash + 1);
        *dev_path          = text;
    } else if (text.compare(0, 3, "uio") == 0) {
        uio       = text;
        *dev_path = "/dev/" + text;
    } else {
        if (!find_uio_device(ref, dev_path, map_size)) {
            return false;
        }
        *resolved_name = text;
        return true;
    }

    if (!parse_uio_map_size(uio, map_size)) {
        LOGE("UIO override %s has no readable map0 size under /sys/class/uio/%s", ref, uio.c_str());
        return false;
    }
    if (!read_text_file("/sys/class/uio/" + uio + "/name", resolved_name)) {
        *resolved_name = "?";
    }
    return true;
}

static bool map_uio_region(const char *        uio_name,
                           const char *        env_name,
                           uint64_t            phys,
                           size_t              advertised_min_size,
                           size_t              required_size,
                           const char *        tag,
                           size_t              requested_map_size,
                           void **             map_base,
                           size_t *            map_size,
                           size_t *            advertised_size,
                           std::string *       source,
                           fpga_mapping_kind * mapping_kind) {
    std::string  dev_path;
    std::string  resolved_name;
    size_t       uio_size     = 0;
    const char * override_ref = env_name ? getenv(env_name) : nullptr;
    if (override_ref && override_ref[0] != '\0') {
        if (!find_uio_device_from_ref(override_ref, &dev_path, &uio_size, &resolved_name)) {
            LOGE("%s=%s could not be resolved for %s", env_name, override_ref, tag);
            return false;
        }
    } else {
        // Multiple DMA channels share a name; select the exact physical channel.
        if (!find_uio_device_by_addr(phys, uio_name, &dev_path, &uio_size, &resolved_name)) {
            return false;
        }
    }
    // Reserved DDR must be the named ddr_high node, not an address-only alias.
    if (strcmp(uio_name, "ddr_high") == 0 && resolved_name != uio_name) {
        LOGE("UIO %s for %s resolved_name=%s; require exact resource name=%s", dev_path.c_str(), tag,
             resolved_name.c_str(), uio_name);
        return false;
    }
    if (uio_size < advertised_min_size) {
        LOGE("UIO %s for %s is too small: advertised=0x%zx required_advertised=0x%zx", dev_path.c_str(), tag,
             uio_size, advertised_min_size);
        return false;
    }

    std::string uio;
    uint64_t    uio_addr   = 0;
    uint64_t    uio_offset = 0;
    if (!uio_name_from_dev_path(dev_path, &uio) || !parse_uio_map_addr(uio, &uio_addr) ||
        !parse_uio_map_offset(uio, &uio_offset)) {
        LOGE("UIO %s for %s has unreadable map0 addr/offset metadata", dev_path.c_str(), tag);
        return false;
    }
    if (uio_addr != phys || uio_offset != 0U) {
        LOGE("UIO %s for %s does not match required resource: expected_phys=0x%llx got_phys=0x%llx map_offset=0x%llx",
             dev_path.c_str(), tag, (unsigned long long) phys, (unsigned long long) uio_addr,
             (unsigned long long) uio_offset);
        return false;
    }

    const size_t actual_map_size = requested_map_size == 0 ? uio_size : requested_map_size;
    if (actual_map_size < required_size || actual_map_size > uio_size) {
        LOGE("UIO %s for %s cannot satisfy requested mapping: requested=0x%zx required=0x%zx advertised=0x%zx",
             dev_path.c_str(), tag, actual_map_size, required_size, uio_size);
        return false;
    }

    int fd = open(dev_path.c_str(), O_RDWR | O_SYNC);
    if (fd < 0) {
        LOGE("open %s for %s failed errno=%d (%s)", dev_path.c_str(), tag, errno, strerror(errno));
        return false;
    }
    void *    ptr         = mmap(nullptr, actual_map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int saved_errno = errno;
    close(fd);
    if (ptr == MAP_FAILED) {
        LOGE("mmap %s for %s size=0x%zx failed errno=%d (%s)", dev_path.c_str(), tag, actual_map_size, saved_errno,
             strerror(saved_errno));
        return false;
    }

    *map_base = ptr;
    *map_size = actual_map_size;
    if (advertised_size) {
        *advertised_size = uio_size;
    }
    if (mapping_kind) {
        *mapping_kind = fpga_mapping_kind::UIO_PHYSICAL;
    }
    *source = dev_path + "(" + resolved_name + ",O_SYNC)";
    return true;
}

// True when a /proc/<pid>/maps line maps the ddr_high device, or /dev/mem inside the reserved DDR range.
static bool fpga_ddr_maps_line_conflicts(const char * line, const std::string & ddr_dev) {
    unsigned long long begin = 0ULL, end = 0ULL, offset = 0ULL;
    char               path[256] = {};
    if (sscanf(line, "%llx-%llx %*s %llx %*s %*s %255s", &begin, &end, &offset, path) != 4 || end <= begin) {
        return false;
    }
    if (ddr_dev == path) {
        return true;
    }
    return strcmp(path, "/dev/mem") == 0 && offset < DDR_END_EXCLUSIVE && DDR_BASE_PHYS < offset + (end - begin);
}

// Must run before any UIO mapping or register access. The kernel drops the lock when the process ends.
static void fpga_ddr_claim_exclusive(void) {
    std::string dev_path;
    std::string name;
    size_t      uio_size = 0;
    if (!find_uio_device_by_addr(DDR_BASE_PHYS, "ddr_high", &dev_path, &uio_size, &name)) {
        fpga_fatal("UIO ddr_high at 0x%llx not found; nothing was mapped", (unsigned long long) DDR_BASE_PHYS);
    }
    g_ddr_lock_fd = open(dev_path.c_str(), O_RDWR | O_SYNC | O_CLOEXEC);
    if (g_ddr_lock_fd < 0) {
        fpga_fatal("cannot open %s for the DDR lock errno=%d (%s)", dev_path.c_str(), errno, strerror(errno));
    }
    if (flock(g_ddr_lock_fd, LOCK_EX | LOCK_NB) != 0) {
        fpga_fatal("%s is locked by another FPGA host process (errno=%d %s); nothing was mapped or written",
                   dev_path.c_str(), errno, strerror(errno));
    }

    // Hosts built before this lock, and other tools, are only visible through their mappings.
    DIR * dir = opendir("/proc");
    if (!dir) {
        fpga_fatal("cannot open /proc to check users of %s errno=%d", dev_path.c_str(), errno);
    }
    int             unreadable = 0;
    struct dirent * ent        = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        char *     end_ptr = nullptr;
        const long pid     = strtol(ent->d_name, &end_ptr, 10);
        if (pid <= 0 || *end_ptr != '\0' || pid == (long) getpid()) {
            continue;
        }
        const std::string proc = std::string("/proc/") + ent->d_name;
        FILE *            fp   = fopen((proc + "/maps").c_str(), "r");
        if (!fp) {
            unreadable += errno == EACCES || errno == EPERM ? 1 : 0;
            continue;
        }
        char line[1024] = {};
        while (fgets(line, sizeof(line), fp)) {
            if (fpga_ddr_maps_line_conflicts(line, dev_path)) {
                std::string comm = "?";
                (void) read_text_file(proc + "/comm", &comm);
                fpga_fatal("reserved DDR is already mapped by pid=%ld (%s); nothing was mapped or written", pid,
                           comm.c_str());
            }
        }
        unreadable += ferror(fp) ? 1 : 0;
        fclose(fp);
    }
    closedir(dir);
    fpga_log_line(true, "DDR_LOCK", true, "device=%s state=exclusive other_users=0 unreadable_processes=%d",
                  dev_path.c_str(), unreadable);
}

static bool map_registers_dma_ddr(void) {
    fpga_ddr_claim_exclusive();
    if (!map_uio_region("dma-controller", "FPGA_DMA_UIO", DMA_BASE_PHYS, sizeof(dma_ctrl), sizeof(dma_ctrl), "ZDMA",
                        0, &g_dma_map_base, &g_dma_map_size, nullptr, &g_dma_map_source, nullptr)) {
        fpga_fatal("Required UIO dma-controller mapping failed; refusing initialization");
    }
    g_dma = (volatile dma_ctrl *) g_dma_map_base;

    // Map only the register/local-memory window up to the SPU windows, not the whole advertised segment.
    if (!map_uio_region("MY_IP", "FPGA_VPU_UIO", REG_BASE_PHYS, VPU_MAP_BYTES, VPU_MAP_BYTES, "MY_IP/VPU",
                        VPU_MAP_BYTES, &g_vpu_map_base, &g_vpu_map_size, nullptr, &g_vpu_map_source, nullptr)) {
        fpga_fatal("Required UIO MY_IP mapping failed; refusing initialization");
    }
    g_vpu = (volatile uint8_t *) g_vpu_map_base;

    if (!fpga_ddr_iomem_preflight()) {
        return false;
    }
    g_ddr_mapping_kind = fpga_mapping_kind::UNKNOWN;
    if (!map_uio_region("ddr_high", "FPGA_DDR_UIO", DDR_BASE_PHYS, DDR_REGION_SIZE, DDR_REQUIRED_BYTES, "ddr_high",
                        g_ddr_requested_map_size, &g_ddr_map_base, &g_ddr_map_size, &g_ddr_advertised_size,
                        &g_ddr_map_source, &g_ddr_mapping_kind)) {
        fpga_fatal("Required UIO ddr_high mapping failed; refusing initialization");
    }
    g_ddr = (uint8_t *) g_ddr_map_base;
    return true;
}

static bool configure_ddr_mapping_policy(void) {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        LOGE("cannot determine page size for ddr_high mapping");
        return false;
    }

    g_p2_weight_residency_budget_mb = 0;
    g_ddr_requested_map_size = align_up_size(DDR_REQUIRED_BYTES, (size_t) page_size);
    if (g_p2_weight_residency_requested) {
        long long residency_mb = P2_WEIGHT_RESIDENCY_DEFAULT_MB;
        const char * value = getenv("FPGA_P2_RESIDENCY_MB");
        if (value && *value) {
            char * end = nullptr;
            errno = 0;
            residency_mb = strtoll(value, &end, 10);
            if (errno != 0 || end == value || *end != '\0' ||
                residency_mb < P2_WEIGHT_RESIDENCY_MIN_MB || residency_mb > P2_WEIGHT_RESIDENCY_MAX_MB ||
                residency_mb % P2_WEIGHT_RESIDENCY_STEP_MB != 0) {
                LOGE("invalid FPGA_P2_RESIDENCY_MB='%s': expected a multiple of %lld in [%lld,%lld] MiB",
                     value, P2_WEIGHT_RESIDENCY_STEP_MB, P2_WEIGHT_RESIDENCY_MIN_MB, P2_WEIGHT_RESIDENCY_MAX_MB);
                return false;
            }
        }
        const uint64_t required_bytes = (uint64_t) WEIGHT_CACHE_BASE + (uint64_t) residency_mb * 1024ULL * 1024ULL;
        if (required_bytes > DDR_REGION_SIZE) {
            LOGE("P2 residency range exceeds reserved DDR: budget_mb=%lld required=0x%llx region=0x%zx", residency_mb,
                 (unsigned long long) required_bytes, DDR_REGION_SIZE);
            return false;
        }
        g_p2_weight_residency_budget_mb = residency_mb;
        g_ddr_requested_map_size = align_up_size((size_t) required_bytes, (size_t) page_size);
    }
    return true;
}

static bool p2_physical_ddr_mapping_active(void) {
    return g_p2_init_requested && g_ddr_mapping_kind == fpga_mapping_kind::UIO_PHYSICAL;
}

// CPU->device: readback commit before DMA reads. Device->CPU: DSB before CPU reads.
static bool fpga_p2_ddr_sync(uint32_t off, size_t bytes, bool device_to_cpu, const char * tag) {
    if (!ddr_range_fits(off, bytes)) {
        LOGE("P2 DDR sync range overflow tag=%s off=0x%08x bytes=%zu mapped_size=0x%zx", tag ? tag : "?", off, bytes,
             g_ddr_map_size);
        return false;
    }
    if (!p2_physical_ddr_mapping_active()) {
        LOGE(
            "P2 DDR sync requires an admitted physical ddr_high mapping tag=%s map_kind=%s; refusing before "
            "data-plane transfer",
            tag ? tag : "?", fpga_mapping_kind_name(g_ddr_mapping_kind));
        return false;
    }

    if (device_to_cpu) {
        mmio_fence();
    } else {
        fpga_ddr_staging_readback_commit(off, bytes);
    }
    return true;
}

static bool phys_to_ddr_offset(uint64_t phys, size_t bytes, uint32_t * off) {
    if (!off || bytes == 0U || phys < DDR_BASE_PHYS) {
        return false;
    }
    const uint64_t delta = phys - DDR_BASE_PHYS;
    if (delta > UINT32_MAX || delta > (uint64_t) g_ddr_map_size ||
        (uint64_t) bytes > (uint64_t) g_ddr_map_size - delta) {
        return false;
    }
    *off = (uint32_t) delta;
    return true;
}

static bool phys_range_fits(uint64_t phys, size_t bytes, uint64_t base, size_t mapped_size) {
    if (bytes == 0U || phys < base) {
        return false;
    }
    const uint64_t delta = phys - base;
    return delta <= (uint64_t) mapped_size && (uint64_t) bytes <= (uint64_t) mapped_size - delta;
}

// DSB plus reads of the first and last word drain posted stores before ZDMA reads the range.
static void fpga_ddr_staging_readback_commit(uint32_t off, size_t bytes) {
    if (bytes == 0U || (off & 0x3U) != 0U || (bytes & 0x3U) != 0U) {
        fpga_fatal("DDR staging commit requires a non-empty 32-bit range off=0x%08x bytes=%zu", off, bytes);
    }
    mmio_fence();
    const volatile uint32_t * const first = (volatile const uint32_t *) ddr_ptr(off, sizeof(uint32_t));
    const volatile uint32_t * const last =
        (volatile const uint32_t *) ddr_ptr(off + (uint32_t) bytes - sizeof(uint32_t), sizeof(uint32_t));
    const uint32_t first_value = *first;
    const uint32_t last_value  = *last;
    (void) first_value;
    (void) last_value;
    mmio_fence();
}

// ===== 5. ZDMA =====

static void zdma_set_addr(volatile U32 * lo, volatile U32 * hi, uint64_t value) {
    *lo = (U32) (value & 0xFFFFFFFFULL);
    *hi = (U32) (value >> 32);
}

static uint64_t zdma_read_addr(volatile U32 * lo, volatile U32 * hi) {
    return (uint64_t) *lo | ((uint64_t) *hi << 32);
}

// W1C channel counter (as XZDma_TotalByteClear); left uncleared it eventually raises BYTE_CNT_OVRFL.
static uint32_t zdma_total_byte_clear(void) {
    if (!dma_is_mapped()) {
        return 0;
    }
    const uint32_t total = g_dma->ZDMA_CH_TOTAL_BYTE;
    if (total != 0U) {
        g_dma->ZDMA_CH_TOTAL_BYTE = total;
        mmio_fence();
    }
    return total;
}

static void zdma_clear_descriptors(void) {
    g_dma->ZDMA_CH_SRC_DSCR_WORD0 = 0;
    g_dma->ZDMA_CH_SRC_DSCR_WORD1 = 0;
    g_dma->ZDMA_CH_SRC_DSCR_WORD2 = 0;
    g_dma->ZDMA_CH_SRC_DSCR_WORD3 = 0;
    g_dma->ZDMA_CH_DST_DSCR_WORD0 = 0;
    g_dma->ZDMA_CH_DST_DSCR_WORD1 = 0;
    g_dma->ZDMA_CH_DST_DSCR_WORD2 = 0;
    g_dma->ZDMA_CH_DST_DSCR_WORD3 = 0;
    g_dma->ZDMA_CH_WR_ONLY_WORD0  = 0;
    g_dma->ZDMA_CH_WR_ONLY_WORD1  = 0;
    g_dma->ZDMA_CH_WR_ONLY_WORD2  = 0;
    g_dma->ZDMA_CH_WR_ONLY_WORD3  = 0;
    g_dma->ZDMA_CH_SRC_START_LSB  = 0;
    g_dma->ZDMA_CH_SRC_START_MSB  = 0;
    g_dma->ZDMA_CH_DST_START_LSB  = 0;
    g_dma->ZDMA_CH_DST_START_MSB  = 0;
}

// Read-only check before fpga_dma_init(): refuse a channel still enabled by another owner.
static bool p2_zdma_preinit_passive_gate(void) {
    if (!dma_is_mapped()) {
        LOGE("P2 pre-init ZDMA gate has no mapped channel");
        return false;
    }

    return (g_dma->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) == 0U;
}

static bool fpga_dma_init(void) {
    if (!dma_is_mapped()) {
        LOGE("ZDMA register pointer is not mapped");
        return false;
    }

    g_dma->ZDMA_ERR_CTRL     = 0x00000001;
    g_dma->ZDMA_CH_ISR       = ZDMA_ISR_CLEAR_ALL;  // W1C: drop sticky state from a prior process
    g_dma->ZDMA_CH_IMR       = 0x00000FFF;
    g_dma->ZDMA_CH_IEN       = 0x00000000;
    g_dma->ZDMA_CH_IDS       = 0x00000000;
    g_dma->ZDMA_CH_CTRL0     = 0x00000080;
    g_dma->ZDMA_CH_CTRL1     = 0x000003FF;
    g_dma->ZDMA_CH_FCI       = 0x00000000;
    g_dma->ZDMA_CH_STATUS    = 0x00000000;
    g_dma->ZDMA_CH_DATA_ATTR = ZDMA_DATA_ATTR_AXCACHE;
    g_dma->ZDMA_CH_DSCR_ATTR = 0x00000000;
    zdma_clear_descriptors();
    g_dma->ZDMA_CH_RATE_CTRL    = 0x00000000;
    g_dma->ZDMA_CH_IRQ_SRC_ACCT = 0x00000000;
    g_dma->ZDMA_CH_IRQ_DST_ACCT = 0x00000000;
    g_dma->ZDMA_CH_CTRL2        = 0x00000000;
    mmio_fence();
    (void) zdma_total_byte_clear();

    return true;
}

// Descriptors must not change while CTRL2.EN is set; hardware clears EN when the transfer ends.
static bool zdma_wait_channel_disabled(const char * tag, const char * phase) {
    if (!dma_is_mapped()) {
        LOGE("ZDMA completion gate has no mapped channel tag=%s phase=%s", tag ? tag : "?", phase ? phase : "?");
        return false;
    }

    const long long t0    = now_us();
    long long       polls = 0;
    while ((g_dma->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
        if (now_us() - t0 > g_dma_timeout_us) {
            LOGE("ZDMA EN timeout tag=%s phase=%s status=0x%08x state=%u isr=0x%08x ctrl2=0x%08x polls=%lld",
                 tag ? tag : "?", phase ? phase : "?", g_dma->ZDMA_CH_STATUS,
                 g_dma->ZDMA_CH_STATUS & ZDMA_STATUS_STATE_MASK, g_dma->ZDMA_CH_ISR, g_dma->ZDMA_CH_CTRL2, polls);
            zdma_dump(tag);
            return false;
        }
        ++polls;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
    mmio_fence();
    return true;
}

// Clear sticky DMA_DONE and read it back as clear, so the next wait cannot see a stale DONE.
static bool zdma_clear_isr_for_new_transfer(const char * tag) {
    if (!dma_is_mapped()) {
        LOGE("ZDMA ISR-clear gate has no mapped channel tag=%s", tag ? tag : "?");
        return false;
    }

    g_dma->ZDMA_CH_ISR = ZDMA_ISR_CLEAR_ALL;
    mmio_fence();

    const long long t0                  = now_us();
    long long       polls               = 0;
    const uint32_t  completion_or_error = ZDMA_ISR_DMA_DONE | ZDMA_ISR_ERROR_MASK;
    while (true) {
        const uint32_t isr = g_dma->ZDMA_CH_ISR;
        if ((isr & completion_or_error) == 0U) {
            mmio_fence();
            return true;
        }
        if (now_us() - t0 > g_dma_timeout_us) {
            char errors[160];
            zdma_format_error_mask(isr, errors, sizeof(errors));
            LOGE(
                "ZDMA ISR clear timeout tag=%s isr=0x%08x errors=%s ctrl2=0x%08x polls=%lld; refusing to start with a "
                "stale completion event",
                tag ? tag : "?", isr, errors, g_dma->ZDMA_CH_CTRL2, polls);
            zdma_dump(tag);
            return false;
        }
        ++polls;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

// Completion is DMA_DONE && !EN; EN alone can still show the pre-START idle state.
static bool zdma_wait_transfer_complete(const char *                  tag,
                                        zdma_completion_info_t *       info,
                                        const fpga_dma_poll_hook_t *   poll_hook = nullptr,
                                        long long                      launch_us = 0,
                                        long long *                    hook_us = nullptr,
                                        long long *                    hook_calls = nullptr,
                                        long long *                    done_after_hook = nullptr) {
    if (hook_us) *hook_us = 0;
    if (hook_calls) *hook_calls = 0;
    if (done_after_hook) *done_after_hook = 0;
    if (!dma_is_mapped()) {
        LOGE("ZDMA completion gate has no mapped channel tag=%s", tag ? tag : "?");
        return false;
    }

    const long long t0                 = launch_us > 0 ? launch_us : now_us();
    long long       polls              = 0;
    bool            saw_enabled        = false;
    bool            previous_poll_hook = false;
    while (true) {
        const uint32_t ctrl2    = g_dma->ZDMA_CH_CTRL2;
        const uint32_t isr      = g_dma->ZDMA_CH_ISR;
        const uint32_t status   = g_dma->ZDMA_CH_STATUS;
        const bool     enabled  = (ctrl2 & ZDMA_CTRL2_EN) != 0U;
        const bool     dma_done = (isr & ZDMA_ISR_DMA_DONE) != 0U;

        fpga_dma_profile_observe((isr & ZDMA_ISR_ERROR_MASK) != 0U, dma_done, enabled);

        saw_enabled = saw_enabled || enabled;
        if (info) {
            info->status      = status;
            info->isr         = isr;
            info->ctrl2       = ctrl2;
            info->polls       = polls;
            info->saw_enabled = saw_enabled;
        }
        if ((isr & ZDMA_ISR_ERROR_MASK) != 0U) {
            char errors[160];
            zdma_format_error_mask(isr, errors, sizeof(errors));
            LOGE(
                "ZDMA error tag=%s status=0x%08x state=%u isr=0x%08x errors=%s ctrl2=0x%08x total_bytes=0x%08x "
                "saw_enabled=%d polls=%lld",
                tag ? tag : "?", status, status & ZDMA_STATUS_STATE_MASK, isr, errors, ctrl2, g_dma->ZDMA_CH_TOTAL_BYTE,
                saw_enabled ? 1 : 0, polls);
            zdma_dump(tag);
            return false;
        }
        if (dma_done && !enabled) {
            if (previous_poll_hook && done_after_hook) ++*done_after_hook;
            mmio_fence();
            return true;
        }
        if (now_us() - t0 > g_dma_timeout_us) {
            LOGE(
                "ZDMA completion timeout tag=%s status=0x%08x state=%u isr=0x%08x ctrl2=0x%08x total_bytes=0x%08x "
                "dma_done=%d saw_enabled=%d polls=%lld",
                tag ? tag : "?", status, status & ZDMA_STATUS_STATE_MASK, isr, ctrl2, g_dma->ZDMA_CH_TOTAL_BYTE,
                dma_done ? 1 : 0, saw_enabled ? 1 : 0, polls);
            zdma_dump(tag);
            return false;
        }
        // The hook runs host-side work on a disjoint DDR slot and may set up the next tile; it never
        // touches channel 0.
        previous_poll_hook = false;
        bool hook_ok = true;
        if (poll_hook && poll_hook->fn) {
            const long long hook_start = hook_us ? now_us() : 0;
            hook_ok = poll_hook->fn(poll_hook->context, now_us() - t0);
            if (hook_us) *hook_us += now_us() - hook_start;
            if (hook_calls) ++*hook_calls;
            previous_poll_hook = true;
        }
        if (!hook_ok) {
            // Drain EN before returning; there is no safe abort while the channel owns the slot.
            if (!zdma_wait_channel_disabled(tag, "poll_hook_failure")) {
                fpga_fatal("ZDMA EN remained set after DMA poll hook failure; refusing slot reuse");
            }
            LOGE("ZDMA poll hook failed tag=%s elapsed_us=%lld", tag ? tag : "?", now_us() - t0);
            return false;
        }
        ++polls;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

static bool fpga_dma_copy_one(uint64_t                         src_phys,
                              uint64_t                         dst_phys,
                              size_t                           bytes,
                              const char *                     tag,
                              const fpga_dma_poll_hook_t *     poll_hook = nullptr) {
    const long long setup_start = now_us();
    fpga_dma_profile_transfer profile(tag, bytes);
    if (!dma_is_mapped()) {
        LOGE("ZDMA is not mapped for tag=%s", tag ? tag : "?");
        return false;
    }
    if (bytes == 0 || bytes > UINT32_MAX) {
        LOGE("invalid ZDMA byte count tag=%s bytes=%zu", tag ? tag : "?", bytes);
        return false;
    }

    if (!zdma_wait_channel_disabled(tag, "before_descriptor")) {
        return false;
    }
    (void) zdma_total_byte_clear();

    uint32_t src_ddr_off = 0;
    if (phys_to_ddr_offset(src_phys, bytes, &src_ddr_off)) {
        if (!fpga_p2_ddr_sync(src_ddr_off, bytes, false, tag)) {
            return false;
        }
    }

    if (!zdma_clear_isr_for_new_transfer(tag)) {
        return false;
    }
    zdma_set_addr(&g_dma->ZDMA_CH_SRC_DSCR_WORD0, &g_dma->ZDMA_CH_SRC_DSCR_WORD1, src_phys);
    g_dma->ZDMA_CH_SRC_DSCR_WORD2 = (U32) bytes;
    g_dma->ZDMA_CH_SRC_DSCR_WORD3 = 0U;  // no interrupt: the ISR is polled
    zdma_set_addr(&g_dma->ZDMA_CH_DST_DSCR_WORD0, &g_dma->ZDMA_CH_DST_DSCR_WORD1, dst_phys);
    g_dma->ZDMA_CH_DST_DSCR_WORD2 = (U32) bytes;
    g_dma->ZDMA_CH_DST_DSCR_WORD3 = 0U;
    mmio_fence();
    ++g_zdma_lean_setup_desc;

    const long long t0 = now_us();
    profile.launch();
    const long long start_us = now_us();
    g_dma->ZDMA_CH_CTRL2 = ZDMA_CTRL2_START;
    mmio_fence();

    zdma_completion_info_t completion = {};
    long long hook_us = 0, hook_calls = 0, done_after_hook = 0;
    const bool completed = zdma_wait_transfer_complete(tag, &completion, poll_hook, t0,
                                                       &hook_us, &hook_calls, &done_after_hook);
    const long long wait_end = now_us();
    if (!completed) {
        if (poll_hook && !zdma_wait_channel_disabled(tag, "pipeline_completion_failure")) {
            fpga_fatal("ZDMA EN remained set after pipeline completion failure; refusing slot reuse");
        }
        const uint32_t total_bytes_after_transfer = g_dma->ZDMA_CH_TOTAL_BYTE;
        const uint32_t post_vpu_status            = vpu_is_mapped() ? vpu_rd32(REG_STATUS) : 0U;
        const uint32_t post_vpu_progress          = vpu_is_mapped() ? vpu_rd32(REG_PROGRESS) : 0U;
        LOGE("ZDMA transfer did not complete tag=%s src=0x%llx dst=0x%llx bytes=%zu total_bytes=0x%08x "
             "vpu_status=0x%08x vpu_progress=0x%08x",
             tag ? tag : "?", (unsigned long long) src_phys, (unsigned long long) dst_phys, bytes,
             total_bytes_after_transfer, post_vpu_status, post_vpu_progress);
        return false;
    }

    const long long t1          = now_us();
    uint32_t        dst_ddr_off = 0;
    if (phys_to_ddr_offset(dst_phys, bytes, &dst_ddr_off)) {
        if (!fpga_p2_ddr_sync(dst_ddr_off, bytes, true, tag)) {
            return false;
        }
    }

    if (g_token_timing.active) {
        g_token_timing.zdma_descriptors++;
        g_token_timing.zdma_bytes += bytes;
        g_token_timing.zdma_elapsed_us += t1 - t0;
        g_token_timing.zdma_polls += completion.polls;
        if (completion.polls == 0) {
            g_token_timing.zdma_zero_poll_descriptors++;
        }
        if (completion.saw_enabled) {
            g_token_timing.zdma_saw_enabled_descriptors++;
        }
        const char * const effective_tag = tag ? tag : "";
        size_t split_type = 4;
        if (strstr(effective_tag, "WEIGHT") != nullptr) {
            split_type = 1;
            g_token_timing.zdma_weight_descriptors++;
        } else if (strstr(effective_tag, "ACT") != nullptr) {
            split_type = 0;
            g_token_timing.zdma_act_descriptors++;
        } else if (strstr(effective_tag, "SCALE") != nullptr || strstr(effective_tag, "PARAM") != nullptr) {
            split_type = 2;
            g_token_timing.zdma_scale_descriptors++;
        } else if (strstr(effective_tag, "SPU_OUT") != nullptr || strstr(effective_tag, "RESULT") != nullptr) {
            split_type = 3;
            g_token_timing.zdma_result_descriptors++;
        } else {
            g_token_timing.zdma_other_descriptors++;
        }
        fpga_zdma_split_t & split = g_zdma_split[split_type];
        ++split.desc;
        split.bytes += (long long) bytes;
        split.setup_us += start_us - setup_start;
        split.wait_us += wait_end - start_us;
        split.hook_us += hook_us;
        split.hook_calls += hook_calls;
        split.done_after_hook += done_after_hook;
        split.polls += completion.polls;
    }

    profile.success();
    return true;
}

static bool fpga_dma_write_to_ip(uint32_t offset, size_t bytes, const char * tag) {
    return fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) offset, LMM_BASE_PHYS + (uint64_t) offset, bytes, tag);
}

static bool fpga_dma_read_from_ip(uint32_t offset, size_t bytes, const char * tag) {
    return fpga_dma_copy(LMM_BASE_PHYS + (uint64_t) offset, DDR_BASE_PHYS + (uint64_t) offset, bytes, tag);
}

// Copies larger than g_zdma_max_transfer_bytes go out as ordered chunks.
static bool fpga_dma_copy(uint64_t                     src_phys,
                          uint64_t                     dst_phys,
                          size_t                       bytes,
                          const char *                 tag,
                          const fpga_dma_poll_hook_t * poll_hook) {
    if (bytes == 0U || bytes > UINT32_MAX) {
        LOGE("invalid ZDMA byte count tag=%s bytes=%zu", tag ? tag : "?", bytes);
        return false;
    }
    const bool ddr_to_ip = phys_range_fits(src_phys, bytes, DDR_BASE_PHYS, g_ddr_map_size) &&
                           phys_range_fits(dst_phys, bytes, LMM_BASE_PHYS, g_vpu_map_size);
    const bool ip_to_ddr = phys_range_fits(src_phys, bytes, LMM_BASE_PHYS, g_vpu_map_size) &&
                           phys_range_fits(dst_phys, bytes, DDR_BASE_PHYS, g_ddr_map_size);
    if (!ddr_to_ip && !ip_to_ddr) {
        LOGE(
            "ZDMA physical range rejected tag=%s src=0x%llx dst=0x%llx bytes=%zu ddr=[0x%llx,+0x%zx) "
            "my_ip=[0x%llx,+0x%zx); require one bounded DDR<->MY_IP transfer",
            tag ? tag : "?", (unsigned long long) src_phys, (unsigned long long) dst_phys, bytes,
            (unsigned long long) DDR_BASE_PHYS, g_ddr_map_size, (unsigned long long) LMM_BASE_PHYS, g_vpu_map_size);
        return false;
    }
    if (bytes <= g_zdma_max_transfer_bytes) {
        return fpga_dma_copy_one(src_phys, dst_phys, bytes, tag ? tag : "?", poll_hook);
    }

    const size_t chunk_bytes = g_zdma_max_transfer_bytes;
    const size_t chunk_count = (bytes + chunk_bytes - 1U) / chunk_bytes;
    for (size_t chunk = 0U; chunk < chunk_count; ++chunk) {
        const size_t offset     = chunk * chunk_bytes;
        const size_t this_bytes = std::min(chunk_bytes, bytes - offset);
        char         chunk_tag[48];
        snprintf(chunk_tag, sizeof(chunk_tag), "%s[%zu/%zu]", tag ? tag : "?", chunk + 1U, chunk_count);
        if (!fpga_dma_copy_one(src_phys + (uint64_t) offset, dst_phys + (uint64_t) offset, this_bytes, chunk_tag,
                               poll_hook)) {
            return false;
        }
    }
    return true;
}

struct fpga_dma_seg_t {
    uint64_t src;
    uint64_t dst;
    size_t   bytes;
    size_t   split_type;  // index into g_zdma_split
};

static void zdma_write_linear_dscr(uint32_t off, uint64_t addr, size_t bytes, uint32_t ctrl) {
    volatile uint32_t * const w = (volatile uint32_t *) ddr_ptr(off, sizeof(zdma_linear_dscr_t));
    w[0] = (uint32_t) (addr & 0xFFFFFFFFULL);
    w[1] = (uint32_t) (addr >> 32);
    w[2] = (uint32_t) bytes;
    w[3] = ctrl;
}

// Sends up to ZDMA_CHAIN_MAX DDR->MY_IP segments with one START; ZDMA fetches the descriptors itself.
// Past the CTRL0 write, every return leaves the channel disabled and back in simple mode.
static bool fpga_dma_chain(const fpga_dma_seg_t *       segs,
                           size_t                       count,
                           const char *                 tag,
                           const fpga_dma_poll_hook_t * poll_hook) {
    const long long setup_start = now_us();
    if (!dma_is_mapped()) {
        LOGE("ZDMA chain is not mapped for tag=%s", tag ? tag : "?");
        return false;
    }
    if (!segs || count == 0U || count > ZDMA_CHAIN_MAX) {
        LOGE("ZDMA chain segment count rejected tag=%s count=%zu max=%zu", tag ? tag : "?", count, ZDMA_CHAIN_MAX);
        return false;
    }
    size_t total = 0U;
    for (size_t i = 0U; i < count; ++i) {
        const fpga_dma_seg_t & seg = segs[i];
        if (seg.bytes == 0U || seg.bytes > g_zdma_max_transfer_bytes || seg.split_type >= g_zdma_split.size() ||
            !phys_range_fits(seg.src, seg.bytes, DDR_BASE_PHYS, g_ddr_map_size) ||
            !phys_range_fits(seg.dst, seg.bytes, LMM_BASE_PHYS, g_vpu_map_size)) {
            LOGE("ZDMA chain segment rejected tag=%s segment=%zu/%zu src=0x%llx dst=0x%llx bytes=%zu type=%zu",
                 tag ? tag : "?", i + 1U, count, (unsigned long long) seg.src, (unsigned long long) seg.dst, seg.bytes,
                 seg.split_type);
            return false;
        }
        total += seg.bytes;
    }
    fpga_dma_profile_transfer profile(tag, total);

    if (!zdma_wait_channel_disabled(tag, "before_chain")) {
        return false;
    }
    (void) zdma_total_byte_clear();

    for (size_t i = 0U; i < count; ++i) {
        uint32_t src_ddr_off = 0;
        if (!phys_to_ddr_offset(segs[i].src, segs[i].bytes, &src_ddr_off) ||
            !fpga_p2_ddr_sync(src_ddr_off, segs[i].bytes, false, tag)) {
            LOGE("ZDMA chain source sync failed tag=%s segment=%zu/%zu", tag ? tag : "?", i + 1U, count);
            return false;
        }
    }
    for (size_t i = 0U; i < count; ++i) {
        const uint32_t off = (uint32_t) (i * sizeof(zdma_linear_dscr_t));
        zdma_write_linear_dscr(ZDMA_CHAIN_SRC_OFF + off, segs[i].src, segs[i].bytes,
                               i + 1U == count ? ZDMA_DSCR_CTRL_STOP : 0U);
        zdma_write_linear_dscr(ZDMA_CHAIN_DST_OFF + off, segs[i].dst, segs[i].bytes, 0U);
    }
    const size_t list_bytes = count * sizeof(zdma_linear_dscr_t);
    if (!fpga_p2_ddr_sync(ZDMA_CHAIN_SRC_OFF, list_bytes, false, tag) ||
        !fpga_p2_ddr_sync(ZDMA_CHAIN_DST_OFF, list_bytes, false, tag)) {
        return false;
    }
    if (!zdma_clear_isr_for_new_transfer(tag)) {
        return false;
    }

    g_dma->ZDMA_CH_CTRL0 = ZDMA_CTRL0_CHAIN;
    zdma_set_addr(&g_dma->ZDMA_CH_SRC_START_LSB, &g_dma->ZDMA_CH_SRC_START_MSB,
                  DDR_BASE_PHYS + (uint64_t) ZDMA_CHAIN_SRC_OFF);
    zdma_set_addr(&g_dma->ZDMA_CH_DST_START_LSB, &g_dma->ZDMA_CH_DST_START_MSB,
                  DDR_BASE_PHYS + (uint64_t) ZDMA_CHAIN_DST_OFF);
    mmio_fence();

    const long long t0 = now_us();
    profile.launch();
    const long long start_us = now_us();
    g_dma->ZDMA_CH_CTRL2 = ZDMA_CTRL2_START;
    mmio_fence();

    zdma_completion_info_t completion = {};
    long long hook_us = 0, hook_calls = 0, done_after_hook = 0;
    const bool completed = zdma_wait_transfer_complete(tag, &completion, poll_hook, t0,
                                                       &hook_us, &hook_calls, &done_after_hook);
    const long long wait_end = now_us();
    if (!completed && !zdma_wait_channel_disabled(tag, "chain_completion_failure")) {
        fpga_fatal("ZDMA EN remained set after chain completion failure; refusing slot reuse");
    }
    const uint32_t moved = g_dma->ZDMA_CH_TOTAL_BYTE;
    g_dma->ZDMA_CH_CTRL0 = ZDMA_CTRL0_SIMPLE;
    mmio_fence();
    if (!completed) {
        LOGE("ZDMA chain did not complete tag=%s segments=%zu bytes=%zu total_bytes=0x%08x", tag ? tag : "?", count,
             total, moved);
        return false;
    }
    if ((size_t) moved != total) {
        ++g_zdma_chain_total_byte_errors;
        LOGE("ZDMA chain byte count mismatch tag=%s segments=%zu want=%zu got=%u", tag ? tag : "?", count, total,
             moved);
        return false;
    }

    if (g_token_timing.active) {
        g_token_timing.zdma_descriptors += (long long) count;
        g_token_timing.zdma_bytes += total;
        g_token_timing.zdma_elapsed_us += wait_end - t0;
        g_token_timing.zdma_polls += completion.polls;
        if (completion.polls == 0) {
            g_token_timing.zdma_zero_poll_descriptors++;
        }
        if (completion.saw_enabled) {
            g_token_timing.zdma_saw_enabled_descriptors++;
        }
        for (size_t i = 0U; i < count; ++i) {
            switch (segs[i].split_type) {
                case 0:  g_token_timing.zdma_act_descriptors++;    break;
                case 1:  g_token_timing.zdma_weight_descriptors++; break;
                case 2:  g_token_timing.zdma_scale_descriptors++;  break;
                case 3:  g_token_timing.zdma_result_descriptors++; break;
                default: g_token_timing.zdma_other_descriptors++;  break;
            }
            ++g_zdma_split[segs[i].split_type].desc;
            g_zdma_split[segs[i].split_type].bytes += (long long) segs[i].bytes;
        }
        // One START serves the whole chain, so its time belongs to the first segment's type.
        fpga_zdma_split_t & split = g_zdma_split[segs[0].split_type];
        split.setup_us += start_us - setup_start;
        split.wait_us += wait_end - start_us;
        split.hook_us += hook_us;
        split.hook_calls += hook_calls;
        split.done_after_hook += done_after_hook;
        split.polls += completion.polls;
    }

    profile.success();
    return true;
}

// ZDMA channel 1: bandwidth probe and the dual weight port.
#define DMA1_BASE_PHYS 0x00000000fd510000LL
static constexpr uint32_t FPGA_BW_CTRL0_NORMAL    = 0x00000080;  // same value as fpga_dma_init()
static constexpr uint32_t FPGA_BW_CTRL0_READ_ONLY = 0x000000A0;  // plus XZDMA_CTRL0_RDONLY_MASK

struct fpga_bw_channel_t {
    volatile dma_ctrl * regs;
    uint64_t            src, dst;
};

// Returns nullptr when channel 1 is mapped and idle, else the reason. Nothing is written here.
static const char * fpga_bw_open_dma1(volatile dma_ctrl ** regs, int * fd) {
    std::string dev, name, uio;
    size_t      bytes  = 0;
    uint64_t    offset = 0;
    if (!find_uio_device_by_addr(DMA1_BASE_PHYS, "dma-controller", &dev, &bytes, &name) || bytes != DMA_MMAP_SIZE ||
        !uio_name_from_dev_path(dev, &uio) || !parse_uio_map_offset(uio, &offset) || offset != 0U) {
        return "dma1_uio_not_found";
    }
    *fd = open(dev.c_str(), O_RDWR | O_SYNC | O_CLOEXEC);
    if (*fd < 0) {
        return "dma1_open_failed";
    }
    if (flock(*fd, LOCK_EX | LOCK_NB) != 0) {
        return "dma1_locked_by_other_process";
    }
    void * map = mmap(nullptr, DMA_MMAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, *fd, 0);
    if (map == MAP_FAILED) {
        return "dma1_mmap_failed";
    }
    *regs = static_cast<volatile dma_ctrl *>(map);
    return ((*regs)->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U ? "dma1_already_enabled" : nullptr;
}

// Same transfer settings as fpga_dma_init(), with all interrupts disabled. fpga_bw_launch() writes the
// descriptors and clears TOTAL_BYTE before every transfer.
static void fpga_bw_init_dma1(volatile dma_ctrl * c) {
    c->ZDMA_ERR_CTRL        = 0x00000001;
    c->ZDMA_CH_ISR          = ZDMA_ISR_CLEAR_ALL;
    c->ZDMA_CH_IDS          = 0x00000FFF;
    c->ZDMA_CH_CTRL0        = FPGA_BW_CTRL0_NORMAL;
    c->ZDMA_CH_CTRL1        = 0x000003FF;
    c->ZDMA_CH_FCI          = 0x00000000;
    c->ZDMA_CH_DATA_ATTR    = ZDMA_DATA_ATTR_AXCACHE;
    c->ZDMA_CH_DSCR_ATTR    = 0x00000000;
    c->ZDMA_CH_RATE_CTRL    = 0x00000000;
    c->ZDMA_CH_IRQ_SRC_ACCT = 0x00000000;
    c->ZDMA_CH_IRQ_DST_ACCT = 0x00000000;
    mmio_fence();
}

static bool fpga_bw_launch(const fpga_bw_channel_t & ch, uint32_t bytes) {
    volatile dma_ctrl * c     = ch.regs;
    const uint32_t      total = c->ZDMA_CH_TOTAL_BYTE;
    if (total != 0U) {
        c->ZDMA_CH_TOTAL_BYTE = total;
    }
    c->ZDMA_CH_ISR = ZDMA_ISR_CLEAR_ALL;
    mmio_fence();
    const long long t0 = monotonic_now_us();
    while ((c->ZDMA_CH_ISR & (ZDMA_ISR_DMA_DONE | ZDMA_ISR_ERROR_MASK)) != 0U) {
        if (monotonic_now_us() - t0 > g_dma_timeout_us) {
            return false;
        }
    }
    zdma_set_addr(&c->ZDMA_CH_SRC_DSCR_WORD0, &c->ZDMA_CH_SRC_DSCR_WORD1, ch.src);
    c->ZDMA_CH_SRC_DSCR_WORD2 = bytes;
    c->ZDMA_CH_SRC_DSCR_WORD3 = 0U;
    zdma_set_addr(&c->ZDMA_CH_DST_DSCR_WORD0, &c->ZDMA_CH_DST_DSCR_WORD1, ch.dst);
    c->ZDMA_CH_DST_DSCR_WORD2 = bytes;
    c->ZDMA_CH_DST_DSCR_WORD3 = 0U;
    mmio_fence();
    c->ZDMA_CH_CTRL2 = ZDMA_CTRL2_START;
    mmio_fence();
    return true;
}

// Waits for the channel-1 transfer started by fpga_bw_launch(). Returns false on an AXI error,
// a timeout with EN clear, or a byte count other than want_bytes. EN stuck set is fatal.
static bool fpga_dma1_wait(const char * tag, uint32_t want_bytes) {
    if (!g_dma1) {
        LOGE("ZDMA ch1 is not mapped tag=%s", tag ? tag : "?");
        return false;
    }
    const long long t0    = now_us();
    long long       polls = 0;
    while (true) {
        const uint32_t ctrl2   = g_dma1->ZDMA_CH_CTRL2;
        const uint32_t isr     = g_dma1->ZDMA_CH_ISR;
        const bool     enabled = (ctrl2 & ZDMA_CTRL2_EN) != 0U;
        if ((isr & ZDMA_ISR_ERROR_MASK) != 0U) {
            LOGE("ZDMA ch1 error tag=%s isr=0x%08x", tag ? tag : "?", isr);
            const long long d0 = now_us();
            long long       drain_polls = 0;
            while ((g_dma1->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
                if (now_us() - d0 > g_dma_timeout_us) {
                    fpga_fatal("ZDMA channel 1 EN remained set; refusing slot reuse");
                }
                if ((++drain_polls & 0x3FF) == 0) {
                    sched_yield();
                }
            }
            mmio_fence();
            return false;
        }
        if ((isr & ZDMA_ISR_DMA_DONE) != 0U && !enabled) {
            mmio_fence();
            const uint32_t moved = g_dma1->ZDMA_CH_TOTAL_BYTE;
            if (moved != want_bytes) {
                LOGE("ZDMA ch1 byte count mismatch tag=%s want=%u got=%u", tag ? tag : "?", want_bytes, moved);
                return false;
            }
            return true;
        }
        if (now_us() - t0 > g_dma_timeout_us) {
            if ((g_dma1->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
                fpga_fatal("ZDMA channel 1 EN remained set; refusing slot reuse");
            }
            LOGE("ZDMA ch1 completion timeout tag=%s isr=0x%08x ctrl2=0x%08x polls=%lld", tag ? tag : "?",
                 g_dma1->ZDMA_CH_ISR, g_dma1->ZDMA_CH_CTRL2, polls);
            return false;
        }
        ++polls;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

// Dual-port split of one tile: P row pairs, even pairs first (port 1), then odd pairs (port 2).
static void fpga_dual_weight_split_bytes(const fpga_tile_job_t & job, size_t * even_bytes, size_t * odd_bytes) {
    const size_t P          = job.rows > 0 ? ((size_t) job.rows + 1U) / 2U : 0U;
    const size_t pair_bytes = job.group_beats > 0 ? (size_t) job.group_beats * 32U : 0U;
    *even_bytes             = ((P + 1U) / 2U) * pair_bytes;
    *odd_bytes              = (P / 2U) * pair_bytes;
}

// Even row pairs (plus extra, e.g. SCALE) go out as one channel-0 chain, odd pairs on channel 1, at once.
// Returns only after both channels are idle, so the caller may restore REG_BANK afterwards.
static bool fpga_dual_weight_transfer(const fpga_tile_job_t & job, const fpga_dma_seg_t * extra,
                                      size_t extra_count, const char * tag, const fpga_dma_poll_hook_t * hook) {
    size_t even_bytes = 0U, odd_bytes = 0U;
    fpga_dual_weight_split_bytes(job, &even_bytes, &odd_bytes);
    if (!g_dual_weight_enabled || !g_dma1 || even_bytes + odd_bytes != job.weight_bytes || even_bytes == 0U ||
        even_bytes > DUAL_WINDOW_BYTES || odd_bytes > DUAL_WINDOW_BYTES || 1U + extra_count > ZDMA_CHAIN_MAX ||
        (extra_count > 0U && !extra)) {
        LOGE("DUAL_WEIGHT transfer rejected tag=%s job=%u tile=%u enabled=%d weight_bytes=%zu even_bytes=%zu "
             "odd_bytes=%zu extra=%zu",
             tag ? tag : "?", job.job_id, job.tile_id, g_dual_weight_enabled ? 1 : 0, job.weight_bytes, even_bytes,
             odd_bytes, extra_count);
        return false;
    }
    if (odd_bytes > 0U) {
        const fpga_bw_channel_t ch1 = { g_dma1, DDR_BASE_PHYS + (uint64_t) job.weight_src_off + even_bytes,
                                        DUAL_P2_ODD_PHYS };
        if (!fpga_p2_ddr_sync(job.weight_src_off + (uint32_t) even_bytes, odd_bytes, false, tag) ||
            !fpga_bw_launch(ch1, (uint32_t) odd_bytes)) {
            LOGE("DUAL_WEIGHT ch1 start failed tag=%s job=%u tile=%u odd_bytes=%zu", tag ? tag : "?", job.job_id,
                 job.tile_id, odd_bytes);
            return false;
        }
    }
    fpga_dma_seg_t segs[ZDMA_CHAIN_MAX];
    segs[0] = { DDR_BASE_PHYS + (uint64_t) job.weight_src_off, LMM_BASE_PHYS + (uint64_t) WEIGHT_EVEN_IP_OFF,
                even_bytes, 4U };
    for (size_t i = 0U; i < extra_count; ++i) {
        segs[1U + i] = extra[i];
    }
    const bool ch0_ok = fpga_dma_chain(segs, 1U + extra_count, tag, hook);
    bool       ch1_ok = true;
    if (odd_bytes > 0U) {
        const long long w0 = now_us();
        ch1_ok             = fpga_dma1_wait(tag, (uint32_t) odd_bytes);
        const long long tail_us = now_us() - w0;
        g_dual_ch1_tail_us += tail_us;
        if (ch1_ok && g_token_timing.active) {
            // Channel 1 runs beside channel 0, so only its tail adds time.
            fpga_zdma_split_t & split = g_zdma_split[segs[0].split_type];
            ++split.desc;
            split.bytes += (long long) odd_bytes;
            split.wait_us += tail_us;
            ++g_token_timing.zdma_descriptors;
            ++g_token_timing.zdma_other_descriptors;
            g_token_timing.zdma_bytes += odd_bytes;
            g_token_timing.zdma_elapsed_us += tail_us;
        }
    }
    if (!ch0_ok || !ch1_ok) {
        return false;
    }
    const uint32_t rejects    = vpu_rd32(REG_DUAL_P2_REJECTS);
    const uint32_t collisions = vpu_rd32(REG_DUAL_COLLISIONS);
    if (rejects != g_dual_hw_base[2] || collisions != g_dual_hw_base[3]) {
        LOGE("DUAL_WEIGHT_HW_REJECT job=%u tile=%u p2_rejects=%u collisions=%u", job.job_id, job.tile_id,
             rejects - g_dual_hw_base[2], collisions - g_dual_hw_base[3]);
        return false;
    }
    ++g_dual_transfers;
    g_dual_even_bytes += even_bytes;
    g_dual_odd_bytes += odd_bytes;
    return true;
}

static void zdma_format_error_mask(uint32_t isr, char * out, size_t out_size) {
    struct zdma_error_name_t {
        uint32_t     mask;
        const char * name;
    };

    static constexpr zdma_error_name_t kErrors[] = {
        { 0x00000001U, "INV_APB"            },
        { 0x00000008U, "BYTE_CNT_OVRFL"     },
        { 0x00000010U, "SRC_IRQ_ACCT_OVRFL" },
        { 0x00000020U, "DST_IRQ_ACCT_OVRFL" },
        { 0x00000040U, "AXI_RD_SRC_DSCR"    },
        { 0x00000080U, "AXI_RD_DST_DSCR"    },
        { 0x00000100U, "AXI_RD_DATA"        },
        { 0x00000200U, "AXI_WR_DATA"        },
        { 0x00000800U, "DMA_PAUSE"          },
    };

    if (out_size == 0U) {
        return;
    }
    out[0]                = '\0';
    size_t         used   = 0;
    const uint32_t errors = isr & ZDMA_ISR_ERROR_MASK;
    if (errors == 0U) {
        snprintf(out, out_size, "none");
        return;
    }
    for (const zdma_error_name_t & entry : kErrors) {
        if ((errors & entry.mask) == 0U || used >= out_size) {
            continue;
        }
        const int written = snprintf(out + used, out_size - used, "%s%s", used == 0U ? "" : "|", entry.name);
        if (written <= 0) {
            break;
        }
        const size_t advanced = (size_t) written;
        if (advanced >= out_size - used) {
            used = out_size - 1U;
            break;
        }
        used += advanced;
    }
}

static void zdma_dump(const char * tag) {
    const uint32_t isr = g_dma ? g_dma->ZDMA_CH_ISR : 0xFFFFFFFFU;
    char           errors[160];
    zdma_format_error_mask(isr, errors, sizeof(errors));
    LOGE(
        "ZDMA dump tag=%s status=0x%08x isr=0x%08x errors=%s ctrl0=0x%08x ctrl1=0x%08x ctrl2=0x%08x total_bytes=0x%08x "
        "data_attr=0x%08x cur_src=0x%llx cur_dst=0x%llx src_desc=[0x%08x,0x%08x,0x%08x,0x%08x] "
        "dst_desc=[0x%08x,0x%08x,0x%08x,0x%08x]",
        tag ? tag : "?", g_dma ? g_dma->ZDMA_CH_STATUS : 0xFFFFFFFFU, isr, errors,
        g_dma ? g_dma->ZDMA_CH_CTRL0 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_CTRL1 : 0xFFFFFFFFU,
        g_dma ? g_dma->ZDMA_CH_CTRL2 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_TOTAL_BYTE : 0xFFFFFFFFU,
        g_dma ? g_dma->ZDMA_CH_DATA_ATTR : 0xFFFFFFFFU,
        g_dma ?
            (unsigned long long) zdma_read_addr(&g_dma->ZDMA_CH_SRC_CUR_PYLD_LSB, &g_dma->ZDMA_CH_SRC_CUR_PYLD_MSB) :
            0ULL,
        g_dma ?
            (unsigned long long) zdma_read_addr(&g_dma->ZDMA_CH_DST_CUR_PYLD_LSB, &g_dma->ZDMA_CH_DST_CUR_PYLD_MSB) :
            0ULL,
        g_dma ? g_dma->ZDMA_CH_SRC_DSCR_WORD0 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_SRC_DSCR_WORD1 : 0xFFFFFFFFU,
        g_dma ? g_dma->ZDMA_CH_SRC_DSCR_WORD2 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_SRC_DSCR_WORD3 : 0xFFFFFFFFU,
        g_dma ? g_dma->ZDMA_CH_DST_DSCR_WORD0 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_DST_DSCR_WORD1 : 0xFFFFFFFFU,
        g_dma ? g_dma->ZDMA_CH_DST_DSCR_WORD2 : 0xFFFFFFFFU, g_dma ? g_dma->ZDMA_CH_DST_DSCR_WORD3 : 0xFFFFFFFFU);
}

// ===== 6. VPU/SPU: stream mode, descriptors, banks =====

static inline uint32_t vpu_rd32(uint32_t off) {
    return *(volatile uint32_t *) (g_vpu + off);
}

static inline void vpu_wr32(uint32_t off, uint32_t val) {
    *(volatile uint32_t *) (g_vpu + off) = val;
}

static uint32_t fpga_next_job_id(void) {
    uint32_t id = g_next_job_id++;
    if (id == 0U) {
        id = g_next_job_id++;
    }
    return id;
}

static uint32_t fpga_tensor_id_from_ptr(const struct ggml_tensor * tensor) {
    uintptr_t value = (uintptr_t) tensor;
    value ^= value >> 32;
    value ^= value >> 16;
    return (uint32_t) value;
}

static uint32_t fpga_slot_state_word(int bank, fpga_slot_state_t input_state, fpga_slot_state_t output_state) {
    const uint32_t b = (uint32_t) (bank & 1);
    return ((uint32_t) input_state << (4U * b)) | ((uint32_t) output_state << (16U + 4U * b));
}

static void vpu_select_banks(int wr_bank, int rd_bank) {
    if (!g_vpu_pingpong_supported) {
        return;
    }
    vpu_wr32(REG_BANK, ((uint32_t) (wr_bank & 1)) | (((uint32_t) (rd_bank & 1)) << 1));
}

static void vpu_write_tile_descriptor(const fpga_tile_job_t & job,
                                      fpga_slot_state_t       input_state,
                                      fpga_slot_state_t       output_state,
                                      uint32_t                flags) {
    if (!g_vpu_descriptor_supported) {
        return;
    }
    vpu_wr32(REG_JOB_ID, job.job_id);
    vpu_wr32(REG_SLOT_STATE, fpga_slot_state_word(job.bank, input_state, output_state));
    vpu_wr32(REG_TENSOR_ID, job.tensor_id);
    vpu_wr32(REG_ROW0, (uint32_t) job.row0);
    vpu_wr32(REG_K_BLOCK0, (uint32_t) job.k_block0);
    vpu_wr32(REG_GROUP_BLOCKS, (uint32_t) job.group_blocks);
    vpu_wr32(REG_TOKEN_ID, (uint32_t) g_current_seq_pos);
    vpu_wr32(REG_DESC_FLAGS, flags);
}

// The final FREE/FREE commit before a pending host read is fenced and read back.
static bool fpga_write_post_spu_descriptor(const fpga_tile_job_t & job,
                                           fpga_slot_state_t       input_state,
                                           fpga_slot_state_t       output_state,
                                           uint32_t                flags,
                                           const char *            phase,
                                           bool                    final_free_free,
                                           bool                    force_readback = false,
                                           int                     bank_regs = -1) {  // bank REG_BANK holds now
    if (!g_vpu_descriptor_supported) {
        return true;
    }
    vpu_write_tile_descriptor(job, input_state, output_state, flags);
    if (!(final_free_free && force_readback)) {
        return true;
    }

    const uint32_t slot_state = fpga_slot_state_word(job.bank, input_state, output_state);
    mmio_fence();
    const fpga_p2_descriptor_words_t actual = {
        vpu_rd32(REG_BANK),      vpu_rd32(REG_BANK_STAT),  vpu_rd32(REG_JOB_ID),   vpu_rd32(REG_SLOT_STATE),
        vpu_rd32(REG_TENSOR_ID), vpu_rd32(REG_ROW0),       vpu_rd32(REG_K_BLOCK0), vpu_rd32(REG_GROUP_BLOCKS),
        vpu_rd32(REG_TOKEN_ID),  vpu_rd32(REG_DESC_FLAGS),
    };
    const uint32_t bank          = (uint32_t) ((bank_regs >= 0 ? bank_regs : job.bank) & 1);
    const uint32_t expected_bank = bank | (bank << 1);
    const bool     exact_match = (actual.bank & 0x3U) == expected_bank && (actual.bank_stat & 0x3U) == expected_bank &&
                                 actual.job_id == job.job_id && actual.slot_state == slot_state &&
                                 actual.tensor_id == job.tensor_id && actual.row0 == (uint32_t) job.row0 &&
                                 actual.k_block0 == (uint32_t) job.k_block0 &&
                                 actual.group_blocks == (uint32_t) job.group_blocks &&
                                 actual.token_id == (uint32_t) g_current_seq_pos && actual.desc_flags == flags;
    if (!exact_match) {
        LOGE(
            "P2_POST_SPU_FREE_READBACK_FAIL phase=%s job=%u bank=%d tile=%u expected_bank=0x%08x "
            "expected_slot_state=0x%08x expected_desc_flags=0x%08x actual_bank=0x%08x actual_bank_stat=0x%08x "
            "actual_job_id=0x%08x actual_slot_state=0x%08x actual_tensor_id=0x%08x actual_row0=0x%08x "
            "actual_k_block0=0x%08x actual_group_blocks=0x%08x actual_token_id=0x%08x actual_desc_flags=0x%08x "
            "action=abort_before_tile_boundary_no_cpu_native",
            phase, job.job_id, job.bank, job.tile_id, expected_bank, slot_state, flags, actual.bank, actual.bank_stat,
            actual.job_id, actual.slot_state, actual.tensor_id, actual.row0, actual.k_block0, actual.group_blocks,
            actual.token_id, actual.desc_flags);
        return false;
    }
    return true;
}

static bool fpga_commit_p2_dma_filling_descriptor(const fpga_tile_job_t & job) {
    if (!g_p2_init_requested) {
        return true;
    }

    const uint32_t                   bank          = (uint32_t) (job.bank & 1);
    const uint32_t                   expected_bank = bank | (bank << 1);
    const fpga_p2_descriptor_words_t expected      = {
        expected_bank,
        expected_bank,
        job.job_id,
        fpga_slot_state_word(job.bank, FPGA_SLOT_DMA_FILLING, FPGA_SLOT_FREE),
        job.tensor_id,
        (uint32_t) job.row0,
        (uint32_t) job.k_block0,
        (uint32_t) job.group_blocks,
        (uint32_t) g_current_seq_pos,
        0x00000101U,
    };

    mmio_fence();
    const fpga_p2_descriptor_words_t actual = {
        vpu_rd32(REG_BANK),      vpu_rd32(REG_BANK_STAT),  vpu_rd32(REG_JOB_ID),   vpu_rd32(REG_SLOT_STATE),
        vpu_rd32(REG_TENSOR_ID), vpu_rd32(REG_ROW0),       vpu_rd32(REG_K_BLOCK0), vpu_rd32(REG_GROUP_BLOCKS),
        vpu_rd32(REG_TOKEN_ID),  vpu_rd32(REG_DESC_FLAGS),
    };
    const bool match = (actual.bank & 0x3U) == expected.bank && (actual.bank_stat & 0x3U) == expected.bank_stat &&
                       actual.job_id == expected.job_id && actual.slot_state == expected.slot_state &&
                       actual.tensor_id == expected.tensor_id && actual.row0 == expected.row0 &&
                       actual.k_block0 == expected.k_block0 && actual.group_blocks == expected.group_blocks &&
                       actual.token_id == expected.token_id && actual.desc_flags == expected.desc_flags;
    if (!match) {
        LOGE(
            "P2 descriptor commit mismatch job=%u bank=%d tile=%u expected bank_bits=0x%08x bank_stat_bits=0x%08x "
            "job_id=0x%08x slot_state=0x%08x tensor_id=0x%08x row0=0x%08x k_block0=0x%08x group_blocks=0x%08x "
            "token_id=0x%08x desc_flags=0x%08x actual bank=0x%08x bank_stat=0x%08x job_id=0x%08x slot_state=0x%08x "
            "tensor_id=0x%08x row0=0x%08x k_block0=0x%08x group_blocks=0x%08x token_id=0x%08x desc_flags=0x%08x "
            "action=abort_before_act_dma no_retry=1 no_reset=1 no_fallback=1",
            job.job_id, job.bank, job.tile_id, expected.bank, expected.bank_stat, expected.job_id, expected.slot_state,
            expected.tensor_id, expected.row0, expected.k_block0, expected.group_blocks, expected.token_id,
            expected.desc_flags, actual.bank, actual.bank_stat, actual.job_id, actual.slot_state, actual.tensor_id,
            actual.row0, actual.k_block0, actual.group_blocks, actual.token_id, actual.desc_flags);
        return false;
    }
    return true;
}

static bool vpu_verify_done_job(const fpga_tile_job_t & job, uint32_t status) {
    if (!g_vpu_pingpong_supported) {
        return true;
    }

    const uint32_t bank_stat = vpu_rd32(REG_BANK_STAT);
    const uint32_t done_job  = g_vpu_descriptor_supported ? vpu_rd32(REG_DONE_JOB) : job.job_id;
    const int      done_bank = (int) ((bank_stat >> 9) & 1U);
    if (done_bank != (job.bank & 1)) {
        LOGE(
            "VPU done bank mismatch tensor=%s tile=%u job=%u expected_bank=%d done_bank=%d status=0x%08x "
            "bank_stat=0x%08x",
            job.src0 ? job.src0->name : "?", job.tile_id, job.job_id, job.bank & 1, done_bank, status, bank_stat);
        return false;
    }
    if (g_vpu_descriptor_supported && done_job != job.job_id) {
        LOGE(
            "VPU done job mismatch tensor=%s tile=%u expected_job=%u done_job=%u bank=%d status=0x%08x "
            "bank_stat=0x%08x active_job=%u",
            job.src0 ? job.src0->name : "?", job.tile_id, job.job_id, done_job, job.bank & 1, status, bank_stat,
            vpu_rd32(REG_ACTIVE_JOB));
        return false;
    }
    return true;
}

static void configure_vpu(int rows, int col_beats, uint32_t mode) {
    const int cols = col_beats * VPU_NUM_LANES;
    vpu_wr32(REG_ROWS, (uint32_t) rows);
    vpu_wr32(REG_COLS, (uint32_t) cols);
    vpu_wr32(REG_COL_BEATS, (uint32_t) col_beats);
    vpu_wr32(REG_SCALE, VPU_FP16_ONE);
    vpu_wr32(REG_MODE, mode);
    mmio_fence();
}

static bool wait_vpu_done(uint32_t * final_status) {
    const long long t0    = now_us();
    long long       polls = 0;
    while (true) {
        const uint32_t status = vpu_rd32(REG_STATUS);
        if (final_status) {
            *final_status = status;
        }
        if (status & STATUS_ERROR) {
            LOGE("VPU reported error status=0x%08x progress=0x%08x", status, vpu_rd32(REG_PROGRESS));
            return false;
        }
        if (status & STATUS_DONE) {
            return true;
        }
        if (now_us() - t0 > g_ip_timeout_us) {
            LOGE("VPU timeout status=0x%08x progress=0x%08x", status, vpu_rd32(REG_PROGRESS));
            return false;
        }
        polls++;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

// VPU DONE only means the SPU FIFO took the last token; wait for SPU quiescence
// before reusing SPU_PARAM/SPU_OUT.
// status_only: the caller has checked the counters itself, so a quiet STATUS is enough.
static bool wait_spu_stream_quiescent(const char * context, bool require_zero_counters, bool status_only = false) {
    const long long t0    = now_us();
    long long       polls = 0;
    while (true) {
        const uint32_t status        = vpu_rd32(REG_SPU_STREAM_STATUS);
        if (status_only && (status & SPU_STREAM_STATUS_QUIESCENT) != 0U) {
            g_spu_stream_status = status;
            return true;
        }
        const uint32_t count         = vpu_rd32(REG_SPU_STREAM_COUNT);
        const uint32_t done          = vpu_rd32(REG_SPU_STREAM_DONE);
        const uint32_t out           = vpu_rd32(REG_SPU_STREAM_OUT);
        const uint32_t drop          = vpu_rd32(REG_SPU_STREAM_DROP);
        const uint32_t error         = vpu_rd32(REG_SPU_STREAM_ERROR);
        const bool     counters_zero = count == 0U && done == 0U && out == 0U && drop == 0U && error == 0U;
        if ((status & SPU_STREAM_STATUS_QUIESCENT) != 0U && (!require_zero_counters || counters_zero)) {
            g_spu_stream_status = status;
            return true;
        }
        if (now_us() - t0 > g_ip_timeout_us) {
            LOGE(
                "SPU stream quiescence timeout context=%s status=0x%08x count=%u done=%u out=%u drop=%u error=%u "
                "require_zero=%d",
                context ? context : "?", status, count, done, out, drop, error, require_zero_counters ? 1 : 0);
            return false;
        }
        polls++;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

static bool wait_spu_stream_outputs(const fpga_tile_job_t & job, bool status_only = false) {
    const uint32_t  target_out    = job.spu_stream_out_before + (uint32_t) job.rows;
    const uint32_t  expected_raw  = job.spu_stream_count_before + (uint32_t) job.rows * (uint32_t) job.group_blocks;
    const uint32_t  expected_done = job.spu_stream_done_before + 1U;
    const long long t0            = now_us();
    long long       polls         = 0;
    while (true) {
        const long long now         = now_us();
        const uint32_t  count       = vpu_rd32(REG_SPU_STREAM_COUNT);
        const uint32_t  done_count  = vpu_rd32(REG_SPU_STREAM_DONE);
        const uint32_t  out_count   = vpu_rd32(REG_SPU_STREAM_OUT);
        const uint32_t  drop_count  = vpu_rd32(REG_SPU_STREAM_DROP);
        const uint32_t  error_count = vpu_rd32(REG_SPU_STREAM_ERROR);
        if (drop_count != job.spu_stream_drop_before || error_count != job.spu_stream_error_before) {
            LOGE(
                "SPU stream failed job=%u bank=%d expected_raw=%u expected_out=%u count=%u done=%u out=%u "
                "drop_before=%u drop_now=%u error_before=%u error_now=%u active_job=%u done_job=%u bank_stat=0x%08x "
                "progress=0x%08x last_job=%u last_bank=%u",
                job.job_id, job.bank, expected_raw, target_out, count, done_count, out_count,
                job.spu_stream_drop_before, drop_count, job.spu_stream_error_before, error_count,
                vpu_rd32(REG_ACTIVE_JOB), vpu_rd32(REG_DONE_JOB), vpu_rd32(REG_BANK_STAT), vpu_rd32(REG_PROGRESS),
                vpu_rd32(REG_SPU_STREAM_LAST_JOB), vpu_rd32(REG_SPU_STREAM_LAST_BANK));
            return false;
        }
        if (done_count >= expected_done && count != expected_raw) {
            LOGE(
                "SPU stream protocol_mismatch job=%u bank=%d expected_raw=%u count=%u expected_done=%u done=%u out=%u "
                "expected_out=%u active_job=%u done_job=%u bank_stat=0x%08x",
                job.job_id, job.bank, expected_raw, count, expected_done, done_count, out_count, target_out,
                vpu_rd32(REG_ACTIVE_JOB), vpu_rd32(REG_DONE_JOB), vpu_rd32(REG_BANK_STAT));
            return false;
        }
        if (out_count >= target_out) {
            const uint32_t last_job  = vpu_rd32(REG_SPU_STREAM_LAST_JOB);
            const uint32_t last_bank = vpu_rd32(REG_SPU_STREAM_LAST_BANK);
            if (count != expected_raw || done_count != expected_done || last_job != job.job_id ||
                (last_bank & 1U) != (uint32_t) (job.bank & 1)) {
                LOGE(
                    "SPU stream completion_mismatch job=%u bank=%d expected_raw=%u count=%u expected_done=%u done=%u "
                    "expected_out=%u out=%u last_job=%u last_bank=%u",
                    job.job_id, job.bank, expected_raw, count, expected_done, done_count, target_out, out_count,
                    last_job, last_bank);
                return false;
            }
            return wait_spu_stream_quiescent("stream completion", false, status_only);
        }
        if (now - t0 > g_ip_timeout_us) {
            LOGE(
                "SPU stream timeout job=%u bank=%d expected_raw=%u expected_out=%u count=%u done=%u out=%u drop=%u "
                "error=%u active_job=%u done_job=%u bank_stat=0x%08x progress=0x%08x",
                job.job_id, job.bank, expected_raw, target_out, count, done_count, out_count, drop_count, error_count,
                vpu_rd32(REG_ACTIVE_JOB), vpu_rd32(REG_DONE_JOB), vpu_rd32(REG_BANK_STAT), vpu_rd32(REG_PROGRESS));
            return false;
        }
        polls++;
        if ((polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
}

// Stream mode (0 = P2, 1 = P3) may change only while the SPU and stream FIFO are idle;
// the mode is read back before any data-plane write.
static bool fpga_enforce_p2_stream_mode(const char *                context,
                                        fpga_stream_mode_report_t * deferred  = nullptr,
                                        uint32_t                    want_mode = 0U) {
    if (deferred) *deferred = {};
    if (want_mode > 1U) return false;
    if (g_committed_stream_mode == (int) want_mode) {
        return true;
    }

    g_committed_stream_mode = -1;  // stays invalid if any check below fails
    const uint32_t stream_status = vpu_rd32(REG_SPU_STREAM_STATUS);
    const uint32_t spu_status    = vpu_rd32(REG_SPU_CTRL);
    const bool     quiescent     = (stream_status & SPU_STREAM_STATUS_QUIESCENT) != 0U;
    const bool     spu_busy      = (spu_status & 1U) != 0U;
    if (!quiescent || spu_busy) {
        LOGE("P2_STREAM_MODE_REJECT context=%s stream_status=0x%08x spu_status=0x%08x "
             "reason=not_quiescent_or_busy action=no_p2_data_plane_write",
             context ? context : "?", stream_status, spu_status);
        return false;
    }
    if ((vpu_rd32(REG_P3_STREAM_STATUS) & P3_STATUS_LOCK_VALID) != 0U) {
        LOGE("P3 stream mode locked context=%s want=%u", context ? context : "?", want_mode);
        return false;
    }
    mmio_fence();
    vpu_wr32(REG_STREAM_MODE, want_mode);
    ++g_p3_mode_switches;
    mmio_fence();
    const uint32_t mode_readback   = vpu_rd32(REG_STREAM_MODE);
    const uint32_t stream_after    = vpu_rd32(REG_SPU_STREAM_STATUS);
    const uint32_t p3_after        = vpu_rd32(REG_P3_STREAM_STATUS);
    const bool     split_matches   = ((p3_after & P3_STATUS_SPLIT_ENABLE) != 0U) == (want_mode == 1U);
    const bool     mode_matches    = (mode_readback & 1U) == want_mode && split_matches;
    const bool     still_quiescent = (stream_after & SPU_STREAM_STATUS_QUIESCENT) != 0U;
    if (!mode_matches || !still_quiescent) {
        LOGE("P2_STREAM_MODE_FAIL context=%s readback=0x%08x stream_status=0x%08x "
             "mode_matches=%d quiescent=%d action=no_p2_data_plane_write",
             context ? context : "?", mode_readback, stream_after, mode_matches ? 1 : 0,
             still_quiescent ? 1 : 0);
        return false;
    }
    g_committed_stream_mode = (int) want_mode;
    LOGI("P3 STREAM MODE PASS context=%s Chế độ = %u", context ? context : "?", want_mode);
    if (deferred) {
        deferred->recorded = true;
        deferred->status = stream_after;
    } else if (want_mode == 0U) {
        LOGI("P2 STREAM MODE PASS\n  Ngữ cảnh = %s | Chế độ = 0 | Trạng thái stream = 0x%08x",
             context ? context : "?", stream_after);
    }
    return true;
}

static void fpga_p3_split_scale_configure() {
    g_p3_matmul_active = false;
    g_p3_mode_switches = 0;
    g_p3_graph_mode_switches_start = 0;
}

static void fpga_p3_scratch_mmio_self_test() {
    const uint32_t stream = vpu_rd32(REG_SPU_STREAM_STATUS);
    const uint32_t spu    = vpu_rd32(REG_SPU_CTRL);
    const uint32_t p3     = vpu_rd32(REG_P3_STREAM_STATUS);
    if ((stream & SPU_STREAM_STATUS_QUIESCENT) == 0U || (spu & 1U) != 0U ||
        (p3 & P3_STATUS_LOCK_VALID) != 0U) {
        fpga_fatal("P3 SCRATCH MMIO self-test ownership failed stream=0x%08x spu=0x%08x p3=0x%08x",
                   stream, spu, p3);
    }
    for (int phase = 0; phase < 2; ++phase) {
        for (int bank = 0; bank < 2; ++bank) {
            for (int word = 0; word < 32; ++word) {
                const uint32_t value = phase == 0 ? 0xA5000000U | ((uint32_t) bank << 16U) | (uint32_t) word : 0U;
                vpu_wr32(SPU_SCRATCH_BASE + (uint32_t) bank * P3_BANK_BYTES + (uint32_t) word * 4U, value);
            }
        }
        mmio_fence();
        for (int bank = 0; bank < 2; ++bank) {
            for (int word = 0; word < 32; ++word) {
                const uint32_t want = phase == 0 ? 0xA5000000U | ((uint32_t) bank << 16U) | (uint32_t) word : 0U;
                const uint32_t got = vpu_rd32(SPU_SCRATCH_BASE + (uint32_t) bank * P3_BANK_BYTES + (uint32_t) word * 4U);
                if (got != want) {
                    fpga_fatal("P3 SCRATCH MMIO self-test failed bank=%d word=%d got=0x%08x want=0x%08x",
                               bank, word, got, want);
                }
            }
        }
    }
}

static uint32_t fpga_dma_chain_test_word(uint32_t index) {
    return (index * 0x9E3779B1U) ^ 0xA5C35A3CU;  // odd multiplier: every index gives a different word
}

// Returns "ok" or the failed check. Runs before any tile, so PARAM, WEIGHT and their DDR staging are free.
static const char * fpga_dma_chain_self_test_run(double * chain_us, double * simple_us) {
    static constexpr uint32_t PARAM_BYTES  = 64U * 1024U;
    static constexpr uint32_t READBACK_OFF = SPU_PARAM_BASE + PARAM_BYTES;
    static constexpr uint32_t WEIGHT_PART  = 256U * 1024U;
    static constexpr int      TIMING_REPS  = 8;
    static_assert(READBACK_OFF + PARAM_BYTES <= SPU_PARAM_END, "chain self-test exceeds the PARAM staging window");

    const size_t words = PARAM_BYTES / sizeof(uint32_t);
    volatile uint32_t * const want = ddr_checked_u32_ptr(SPU_PARAM_BASE, PARAM_BYTES);
    volatile uint32_t * const got  = ddr_checked_u32_ptr(READBACK_OFF, PARAM_BYTES);
    for (size_t i = 0U; i < words; ++i) {
        want[i] = fpga_dma_chain_test_word((uint32_t) i);
        got[i]  = ~fpga_dma_chain_test_word((uint32_t) i);
    }
    if (!fpga_p2_ddr_sync(READBACK_OFF, PARAM_BYTES, false, "CHAIN_SELFTEST")) {
        return "selftest_transfer";
    }

    const uint64_t ddr_param = DDR_BASE_PHYS + (uint64_t) SPU_PARAM_BASE;
    const uint64_t ip_param  = LMM_BASE_PHYS + (uint64_t) SPU_PARAM_BASE;
    const fpga_dma_seg_t param[3] = {
        { ddr_param,           ip_param,           0x4000U, 2U },
        { ddr_param + 0x4000U, ip_param + 0x4000U, 0x4000U, 2U },
        { ddr_param + 0x8000U, ip_param + 0x8000U, 0x8000U, 2U },
    };
    if (!fpga_dma_chain(param, 3U, "CHAIN_SELFTEST", nullptr) ||
        !fpga_dma_copy(ip_param, DDR_BASE_PHYS + (uint64_t) READBACK_OFF, PARAM_BYTES, "CHAIN_SELFTEST")) {
        return "selftest_transfer";
    }
    for (size_t i = 0U; i < words; ++i) {
        const uint32_t value = got[i];
        if (value != fpga_dma_chain_test_word((uint32_t) i)) {
            LOGE("ZDMA chain self-test mismatch word=%zu got=0x%08x want=0x%08x", i, value,
                 fpga_dma_chain_test_word((uint32_t) i));
            return "selftest_mismatch";
        }
    }

    // Timing only: WEIGHT has no AXI read path, so its contents cannot be checked here.
    const uint64_t ddr_weight = DDR_BASE_PHYS + (uint64_t) WEIGHT_BASE;
    const uint64_t ip_weight  = LMM_BASE_PHYS + (uint64_t) WEIGHT_BASE;
    const fpga_dma_seg_t weight[2] = {
        { ddr_weight,               ip_weight,               WEIGHT_PART, 4U },
        { ddr_weight + WEIGHT_PART, ip_weight + WEIGHT_PART, WEIGHT_PART, 4U },
    };
    const long long t0 = monotonic_now_us();
    for (int rep = 0; rep < TIMING_REPS; ++rep) {
        if (!fpga_dma_chain(weight, 2U, "CHAIN_SELFTEST", nullptr)) {
            return "selftest_transfer";
        }
    }
    const long long t1 = monotonic_now_us();
    for (int rep = 0; rep < TIMING_REPS; ++rep) {
        if (!fpga_dma_copy(ddr_weight, ip_weight, 2U * WEIGHT_PART, "CHAIN_SELFTEST")) {
            return "selftest_transfer";
        }
    }
    *chain_us  = (double) (t1 - t0) / TIMING_REPS;
    *simple_us = (double) (monotonic_now_us() - t1) / TIMING_REPS;
    return "ok";
}

static void fpga_dma_chain_self_test(void) {
    g_zdma_chain_enabled = false;
    g_zdma_chain_scale   = false;
    const uint32_t spu_caps = vpu_rd32(REG_SPU_CAPS);
    double         chain_us = 0.0, simple_us = 0.0;
    const char *   reason   = fpga_dma_chain_self_test_run(&chain_us, &simple_us);
    if (strcmp(reason, "ok") == 0) {
        g_zdma_chain_enabled = true;
        g_zdma_chain_scale   = (spu_caps & SPU_CAP_PARAM_BANK_SPLIT) != 0U;
        if (!g_zdma_chain_scale) {
            reason = "param_bank_split_missing";
        }
    } else {
        if (!zdma_wait_channel_disabled("CHAIN_SELFTEST", "after_failure")) {
            fpga_fatal("ZDMA EN remained set after the chain self-test; refusing the channel");
        }
        g_dma->ZDMA_CH_CTRL0 = ZDMA_CTRL0_SIMPLE;
        mmio_fence();
        if (!zdma_clear_isr_for_new_transfer("CHAIN_SELFTEST")) {
            fpga_fatal("ZDMA ISR did not clear after the chain self-test; refusing the channel");
        }
        LOGE("ZDMA chain self-test failed reason=%s action=use_simple_descriptors", reason);
    }
    fpga_log_line(true, "ZDMA_CHAIN_INIT", true,
                  "enabled=%d scale=%d spu_caps=0x%08x reason=%s chain512k_us=%.2f simple512k_us=%.2f",
                  g_zdma_chain_enabled ? 1 : 0, g_zdma_chain_scale ? 1 : 0, spu_caps, reason, chain_us, simple_us);
}

// ===== 7. Activation quantization =====

static bool quantize_activation_vector_to(const struct ggml_tensor *      src1,
                                          int64_t                         m,
                                          int64_t                         k,
                                          block_q8_0_t *                  out,
                                          fpga_activation_quant_stats_t * stats,
                                          const char *                    consumer_tensor_name,
                                          int                             consumer_layer_id,
                                          int64_t *                       bad_block,
                                          int *                           bad_lane,
                                          float *                         bad_value) {
    const int64_t nb   = k / VPU_QK8_0;
    const char *  base = (const char *) src1->data + m * src1->nb[1];

    // Uses GGML's own quantize_row_q8_0 below so rounding and FP16 scales match the CPU kernel.
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * block_base    = (const float *) (base + ib * VPU_QK8_0 * (int64_t) sizeof(float));
        float         block_max_abs = 0.0f;
        for (int lane = 0; lane < VPU_QK8_0; ++lane) {
            const float value = block_base[lane];
            if (!std::isfinite(value)) {
                long long nan_count       = 0;
                long long inf_count       = 0;
                long long finite_count    = 0;
                int64_t   first_nonfinite = -1;
                float     finite_min      = INFINITY;
                float     finite_max      = -INFINITY;
                for (int64_t i = 0; i < k; ++i) {
                    const float probe = *(const float *) (base + i * (int64_t) sizeof(float));
                    if (std::isnan(probe)) {
                        if (first_nonfinite < 0) {
                            first_nonfinite = i;
                        }
                        nan_count++;
                    } else if (std::isinf(probe)) {
                        if (first_nonfinite < 0) {
                            first_nonfinite = i;
                        }
                        inf_count++;
                    } else {
                        finite_count++;
                        finite_min = std::min(finite_min, probe);
                        finite_max = std::max(finite_max, probe);
                    }
                }
                if (finite_count == 0) {
                    finite_min = NAN;
                    finite_max = NAN;
                }
                LOGE(
                    "ACTIVATION_NONFINITE_DETAIL consumer=%s consumer_layer=%d source=%s col=%lld first_index=%lld "
                    "first_block=%lld first_lane=%d value=%.9g nan_count=%lld inf_count=%lld finite_count=%lld "
                    "finite_min=%.9g finite_max=%.9g src1_type=%d src1_ne=[%lld,%lld,%lld,%lld] "
                    "src1_nb=[%lld,%lld,%lld,%lld]",
                    consumer_tensor_name ? consumer_tensor_name : "?", consumer_layer_id, tensor_name_or_unknown(src1),
                    (long long) m, (long long) first_nonfinite, (long long) ib, lane, value, nan_count, inf_count,
                    finite_count, finite_min, finite_max, (int) src1->type, (long long) src1->ne[0],
                    (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3], (long long) src1->nb[0],
                    (long long) src1->nb[1], (long long) src1->nb[2], (long long) src1->nb[3]);
                if (bad_block) {
                    *bad_block = ib;
                }
                if (bad_lane) {
                    *bad_lane = lane;
                }
                if (bad_value) {
                    *bad_value = value;
                }
                return false;
            }
            block_max_abs = std::max(block_max_abs, std::fabs(value));
        }

        if (stats) {
            stats->max_abs        = std::max(stats->max_abs, block_max_abs);
            const float raw_scale = block_max_abs / 127.0f;
            stats->max_scale      = std::max(stats->max_scale, raw_scale);
            if (raw_scale > VPU_FP16_MAX_FINITE) {
                if (stats->fp16_scale_overflows == 0) {
                    stats->first_overflow_col   = m;
                    stats->first_overflow_block = ib;
                    stats->first_overflow_abs   = block_max_abs;
                    stats->first_overflow_scale = raw_scale;
                }
                stats->fp16_scale_overflows++;
            }
        }
    }

    quantize_row_q8_0((const float *) base, out, k);
    return true;
}

static bool ensure_quantized_activation_matrix(const struct ggml_tensor *  src1,
                                               int64_t                     m,
                                               int64_t                     k,
                                               std::vector<block_q8_0_t> & act_blocks_all,
                                               const char *                tensor_name,
                                               int                         layer_id) {
    const int64_t nb = k / VPU_QK8_0;
    if (nb <= 0 || (uint64_t) m > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) nb) {
        LOGE("activation quantization allocation overflow tensor=%s layer=%d K=%lld M=%lld blocks_per_col=%lld",
             tensor_name ? tensor_name : "?", layer_id, (long long) k, (long long) m, (long long) nb);
        return false;
    }
    const size_t total_blocks = (size_t) m * (size_t) nb;
    act_blocks_all.resize(total_blocks);
    fpga_activation_quant_stats_t stats = {};
    stats.first_overflow_col            = -1;
    stats.first_overflow_block          = -1;
    for (int64_t col = 0; col < m; ++col) {
        block_q8_0_t * col_blocks = &act_blocks_all[(size_t) col * (size_t) nb];
        int64_t        bad_block  = -1;
        int            bad_lane   = -1;
        float          bad_value  = 0.0f;
        if (!quantize_activation_vector_to(src1, col, k, col_blocks, &stats, tensor_name, layer_id, &bad_block,
                                           &bad_lane, &bad_value)) {
            LOGE(
                "ACTIVATION_NONFINITE tensor=%s layer=%d col=%lld block=%lld lane=%d value=%.9g; refusing to quantize "
                "invalid F32 activation",
                tensor_name ? tensor_name : "?", layer_id, (long long) col, (long long) bad_block, bad_lane, bad_value);
            return false;
        }
    }

    if (stats.fp16_scale_overflows > 0) {
        g_activation_scale_fp16_overflows += stats.fp16_scale_overflows;
        LOGE(
            "ACTIVATION_SCALE_FP16_OVERFLOW tensor=%s layer=%d count=%lld first_col=%lld first_block=%lld "
            "first_amax=%.9g first_scale=%.9g max_amax=%.9g max_scale=%.9g; GGML Q8_0 stores d as FP16, so FPGA "
            "execution must stop instead of substituting an FP32-only scale",
            tensor_name ? tensor_name : "?", layer_id, stats.fp16_scale_overflows, (long long) stats.first_overflow_col,
            (long long) stats.first_overflow_block, stats.first_overflow_abs, stats.first_overflow_scale, stats.max_abs,
            stats.max_scale);
        return false;
    }

    g_activation_cache_misses++;
    return true;
}

// ===== 8. Packing and DMA pipeline =====

static inline uint32_t fpga_p2_pack_scale_entry(uint16_t activation_scale, uint16_t weight_scale) {
    return (uint32_t) activation_scale | ((uint32_t) weight_scale << 16);
}

static bool fpga_p2_checked_scale_shape(int                     rows,
                                        int                     group_blocks,
                                        uint32_t                job_result_values,
                                        uint32_t                job_result_words,
                                        size_t                  job_scale_bytes,
                                        uint32_t                scale_off,
                                        fpga_p2_scale_shape_t * shape) {
    if (!shape || rows <= 0 || group_blocks <= 0 || (scale_off & 0xFU) != 0U) {
        return false;
    }

    const size_t rows_size         = (size_t) rows;
    const size_t group_blocks_size = (size_t) group_blocks;
    if (rows_size > std::numeric_limits<size_t>::max() / group_blocks_size) {
        return false;
    }
    const size_t entries = rows_size * group_blocks_size;
    if (entries > std::numeric_limits<uint32_t>::max() ||
        entries > std::numeric_limits<size_t>::max() - ((size_t) VPU_RESULT_PACK_LANES - 1U)) {
        return false;
    }
    const size_t words = (entries + (size_t) VPU_RESULT_PACK_LANES - 1U) / (size_t) VPU_RESULT_PACK_LANES;
    if (words == 0U || words > std::numeric_limits<uint32_t>::max() ||
        words > std::numeric_limits<size_t>::max() / 16U) {
        return false;
    }
    const size_t bytes = words * 16U;
    if ((bytes & 0xFU) != 0U || job_result_values != (uint32_t) entries ||
        job_result_words != (uint32_t) words || job_scale_bytes != bytes) {
        return false;
    }

    if (words > std::numeric_limits<size_t>::max() / (size_t) VPU_RESULT_PACK_LANES) {
        return false;
    }
    const size_t covered_entries = words * (size_t) VPU_RESULT_PACK_LANES;
    const size_t tail_entries    = covered_entries - entries;
    if (tail_entries > (size_t) VPU_RESULT_PACK_LANES - 1U) {
        return false;
    }

    *shape = {entries, words, bytes, tail_entries};
    return true;
}

static inline size_t fpga_p3_param_bytes(size_t entries) {
    return ((entries + P3_SCALES_PER_WORD - 1U) / P3_SCALES_PER_WORD) * 16U;
}
static inline size_t fpga_p3_scratch_bytes(int G) { return (((size_t) G + 7U) / 8U) * 16U; }

static bool fpga_p3_checked_scale_shape(int rows, int G, size_t * entries, size_t * bytes) {
    if (!entries || !bytes || rows <= 0 || rows > 256 || G <= 0 || G > 64) return false;
    const size_t count = (size_t) rows * (size_t) G;
    const size_t size  = fpga_p3_param_bytes(count);
    if (size > P3_BANK_BYTES) return false;
    *entries = count;
    *bytes   = size;
    return true;
}

static const block_q8_0_t * weight_block_from_base(const struct ggml_tensor * src0,
                                                   const void *               data_base,
                                                   int64_t                    row,
                                                   int64_t                    block) {
    const char * row_base = (const char *) data_base + row * src0->nb[1];
    return (const block_q8_0_t *) row_base + block;
}

static void * fpga_p2_pack_worker_main(void * arg) {
    auto & w = *static_cast<fpga_p2_pack_worker_state_t *>(arg);
    for (;;) {
        const long long spin0 = monotonic_now_us();
        while (!w.task_hint.load(std::memory_order_acquire) && monotonic_now_us() - spin0 < P2_HELPER_SPIN_US) {
            fpga_cpu_relax();
        }
        pthread_mutex_lock(&w.mutex);
        bool slept = false;
        while (!w.stop_requested && !w.task_pending) {
            slept = true;
            (void) pthread_cond_wait(&w.task_cv, &w.mutex);
        }
        if (w.stop_requested) {
            pthread_mutex_unlock(&w.mutex);
            return nullptr;
        }
        const fpga_p2_pack_worker_task_t task = w.task;
        w.task_pending = false;
        w.task_hint.store(false, std::memory_order_relaxed);
        w.busy = true;
        pthread_mutex_unlock(&w.mutex);
        (slept ? w.sleep_takes : w.spin_takes).fetch_add(1, std::memory_order_relaxed);

        const long long service0              = now_us();
        size_t          written_words         = 0U;
        size_t          written_scale_entries = 0U;
        bool            range_success;
        if (task.p3_scale) {
            range_success = fpga_pack_direct_weight_p3scale_pair_range(
                task.dst_words, task.p3_scale_halves, task.src0, task.weight_data_base, task.row0, task.k_block0,
                task.rows, task.group_blocks, task.group_beats, task.pair_begin, task.pair_end, true, &written_words,
                &written_scale_entries);
        } else if (task.fused_scale) {
            range_success = fpga_pack_direct_weight_scale_pair_range(
                task.dst_words, task.scale_words, task.src0, task.weight_data_base, task.activation_data_base,
                task.row0, task.k_block0, task.rows, task.group_blocks, task.group_beats, task.pair_begin,
                task.pair_end, true, &written_words, &written_scale_entries);
        } else {
            range_success = fpga_pack_direct_weight_pair_range(
                task.dst_words, task.src0, task.weight_data_base, task.row0, task.k_block0, task.rows,
                task.group_blocks, task.group_beats, task.pair_begin, task.pair_end, true, &written_words);
        }
        const bool scale_count_ok =
            !(task.fused_scale || task.p3_scale) || written_scale_entries == task.expected_scale_entries;
        const bool success = range_success && written_words == task.expected_words && scale_count_ok;
        mmio_fence();  // stores globally visible before completion is published
        pthread_mutex_lock(&w.mutex);
        w.busy                    = false;
        w.completed_generation    = task.generation;
        w.completed_success       = success;
        w.completed_words         = written_words;
        w.completed_scale_entries = written_scale_entries;
        w.completed_service_us    = now_us() - service0;
        w.completed_mono_us       = monotonic_now_us();
        pthread_cond_broadcast(&w.done_cv);
        pthread_mutex_unlock(&w.mutex);
        w.done_hint.store(task.generation, std::memory_order_release);
    }
}

static bool fpga_p2_pack_worker_start(int worker = 0) {
    if (worker < 0 || worker > 2) return false;
    auto & w = g_p2_pack_workers[worker];
    pthread_mutex_lock(&w.mutex);
    if (w.created || w.task_pending || w.busy) {
        pthread_mutex_unlock(&w.mutex);
        return false;
    }
    w.stop_requested          = false;
    w.completed_generation    = 0U;
    w.completed_success       = false;
    w.completed_words         = 0U;
    w.completed_scale_entries = 0U;
    w.completed_service_us    = 0;
    w.completed_mono_us       = 0;
    w.task_hint.store(false, std::memory_order_relaxed);
    w.done_hint.store(0U, std::memory_order_relaxed);
    const int create_rc = pthread_create(&w.thread, nullptr, fpga_p2_pack_worker_main, &w);
    if (create_rc == 0) {
        w.created = true;
    }
    pthread_mutex_unlock(&w.mutex);
    return create_rc == 0;
}

static bool fpga_p2_pack_worker_next_generation(uint64_t * generation, bool record_dispatch = true, int worker = 0) {
    if (worker < 0 || worker > 2) return false;
    auto & w = g_p2_pack_workers[worker];
    if (!generation) {
        return false;
    }
    const long long lock0 = now_us();
    pthread_mutex_lock(&w.mutex);
    const long long locked = now_us();
    const bool ready = w.created && !w.stop_requested && !w.task_pending && !w.busy && w.next_generation != UINT64_MAX;
    if (ready) {
        *generation = ++w.next_generation;
    }
    const long long unlock0 = now_us();
    pthread_mutex_unlock(&w.mutex);
    const long long unlocked = now_us();
    if (ready && record_dispatch) {
        g_pack_detail[PACK_RESERVE_LOCK] += locked - lock0;
        g_pack_detail[PACK_RESERVE_BODY] += unlock0 - locked;
        g_pack_detail[PACK_RESERVE_UNLOCK] += unlocked - unlock0;
    }
    return ready;
}

static bool fpga_p2_pack_worker_submit(const fpga_p2_pack_worker_task_t & task, bool record_dispatch = true, int worker = 0) {
    if (worker < 0 || worker > 2) return false;
    auto & w = g_p2_pack_workers[worker];
    const long long lock0 = now_us();
    pthread_mutex_lock(&w.mutex);
    const long long locked = now_us();
    if (!w.created || w.stop_requested || w.task_pending || w.busy || task.generation == 0U) {
        pthread_mutex_unlock(&w.mutex);
        return false;
    }
    w.task = task;
    w.task_pending = true;
    const long long unlock0 = now_us();
    pthread_mutex_unlock(&w.mutex);
    const long long unlocked = now_us();
    w.task_hint.store(true, std::memory_order_release);
    // Signal after unlock: the helper re-checks task_pending under the mutex, so no wakeup is lost.
    pthread_cond_signal(&w.task_cv);
    const long long signaled = now_us();
    if (record_dispatch) {
        g_pack_detail[PACK_SUBMIT_LOCK] += locked - lock0;
        g_pack_detail[PACK_SUBMIT_BODY] += unlock0 - locked;
        g_pack_detail[PACK_SUBMIT_SIGNAL] += signaled - unlocked;
        g_pack_detail[PACK_SUBMIT_UNLOCK] += unlocked - unlock0;
    }
    return true;
}

static bool fpga_p2_pack_worker_wait(uint64_t    generation,
                                     size_t *    words,
                                     long long * service_us,
                                     long long * wait_us,
                                     size_t *    scale_entries      = nullptr,
                                     long long * completion_mono_us = nullptr,
                                     int         worker             = 0) {
    if (worker < 0 || worker > 2) return false;
    auto & w = g_p2_pack_workers[worker];
    if (completion_mono_us) {
        *completion_mono_us = 0;
    }
    if (!words || !service_us || !wait_us || generation == 0U) {
        return false;
    }
    const long long wait0 = now_us();
    const long long spin0 = monotonic_now_us();
    while (w.done_hint.load(std::memory_order_acquire) < generation &&
           monotonic_now_us() - spin0 < P2_FINALIZE_SPIN_US) {
        fpga_cpu_relax();
    }
    if (w.done_hint.load(std::memory_order_acquire) >= generation) {
        g_p2_wait_spin_hits++;
    } else {
        g_p2_wait_sleeps++;
    }
    pthread_mutex_lock(&w.mutex);
    while (w.created && w.completed_generation < generation) {
        (void) pthread_cond_wait(&w.done_cv, &w.mutex);
    }
    const bool success = w.created && w.completed_generation == generation && w.completed_success;
    *words = w.completed_words;
    if (scale_entries) {
        *scale_entries = w.completed_scale_entries;
    }
    *service_us = w.completed_service_us;
    if (completion_mono_us && success) {
        *completion_mono_us = w.completed_mono_us;
    }
    pthread_mutex_unlock(&w.mutex);
    *wait_us = now_us() - wait0;
    return success;
}

static void fpga_p2_dma_pipeline_invalidate(fpga_p2_dma_pipeline_lookahead_t * lookahead) {
    if (!lookahead) {
        return;
    }
    bool *         submitted[3]  = { &lookahead->worker_submitted, &lookahead->worker1_submitted,
                                     &lookahead->worker2_submitted };
    const uint64_t generation[3] = { lookahead->generation, lookahead->generation1, lookahead->generation2 };
    for (int worker = 0; worker < 3; ++worker) {
        if (!*submitted[worker]) {
            continue;
        }
        size_t    words = 0U, scales = 0U;
        long long service = 0, wait = 0;
        if (!fpga_p2_pack_worker_wait(generation[worker], &words, &service, &wait, &scales, nullptr, worker)) {
            fpga_fatal("P2 DMA pipeline helper did not publish completion; refusing source-slot reuse");
        }
        *submitted[worker] = false;
    }
    lookahead->valid    = false;
    lookahead->consumed = false;
}

struct fpga_p2_dma_pipeline_scope_guard {
    fpga_p2_dma_pipeline_lookahead_t * lookahead;
    ~fpga_p2_dma_pipeline_scope_guard() {
        if (lookahead && (lookahead->valid || lookahead->worker_submitted || lookahead->worker1_submitted ||
                          lookahead->worker2_submitted)) {
            fpga_p2_dma_pipeline_invalidate(lookahead);
        }
    }
};

// Called under g_mutex during cleanup, before the DDR mapping is released.
static bool fpga_p2_pack_worker_stop(int worker = 0) {
    if (worker < 0 || worker > 2) return false;
    auto & w = g_p2_pack_workers[worker];
    pthread_mutex_lock(&w.mutex);
    if (!w.created) {
        pthread_mutex_unlock(&w.mutex);
        return true;
    }
    if (w.task_pending || w.busy) {
        pthread_mutex_unlock(&w.mutex);
        return false;
    }
    w.stop_requested = true;
    pthread_cond_broadcast(&w.task_cv);
    pthread_mutex_unlock(&w.mutex);

    if (pthread_join(w.thread, nullptr) != 0) {
        return false;
    }

    pthread_mutex_lock(&w.mutex);
    w.created                 = false;
    w.stop_requested          = false;
    w.task_pending            = false;
    w.task_hint.store(false, std::memory_order_relaxed);
    w.busy                    = false;
    w.completed_scale_entries = 0U;
    w.completed_mono_us       = 0;
    pthread_mutex_unlock(&w.mutex);
    return true;
}

static int packed_q8_group_blocks_for_rows(int rows, int remaining_blocks) {
    const int beat_limited_blocks = std::max(1, g_vpu_max_beats / VPU_BLOCK_BEATS);
    const int result_limited_blocks =
        std::max(1, (g_packed_q8_result_words * VPU_RESULT_PACK_LANES) / std::max(1, rows));
    const int max_blocks = std::max(1, std::min(std::min(g_packed_q8_max_blocks, beat_limited_blocks),
                                                result_limited_blocks));
    if (remaining_blocks <= max_blocks) return std::max(1, remaining_blocks);
    // Next-tile WEIGHT prefetch needs equal group_beats, so split into equal K tiles, not full ones plus a tail.
    const int tiles = (remaining_blocks - 1) / max_blocks + 1;
    return (remaining_blocks - 1) / tiles + 1;
}

static bool fpga_p2_dma_pipeline_geometry(size_t   rows,
                                          size_t   group_blocks,
                                          int      group_beats,
                                          size_t * weight_bytes,
                                          size_t * scale_bytes,
                                          size_t * pair_count,
                                          size_t * words_per_pair,
                                          size_t * scale_entries,
                                          bool     p3 = false) {
    if (!weight_bytes || !scale_bytes || !pair_count || !words_per_pair || !scale_entries || rows == 0U ||
        rows > (size_t) g_vpu_max_rows || group_blocks == 0U || group_blocks > (size_t) INT_MAX ||
        group_blocks > (size_t) INT_MAX / (size_t) VPU_BLOCK_BEATS || group_beats <= 0 ||
        group_beats > g_vpu_max_beats) {
        return false;
    }
    if (rows > (size_t) std::numeric_limits<int>::max() ||
        group_beats != (int) (group_blocks * (size_t) VPU_BLOCK_BEATS)) {
        return false;
    }
    const size_t weight = weight_window_bytes_for_rows((int) rows, group_beats);
    if (rows > std::numeric_limits<size_t>::max() / group_blocks) {
        return false;
    }
    const size_t entries = rows * group_blocks;
    if (entries == 0U || entries > std::numeric_limits<size_t>::max() - ((size_t) VPU_RESULT_PACK_LANES - 1U)) {
        return false;
    }
    const size_t result_words = (entries + (size_t) VPU_RESULT_PACK_LANES - 1U) / (size_t) VPU_RESULT_PACK_LANES;
    if (result_words == 0U || result_words > std::numeric_limits<size_t>::max() / 16U) {
        return false;
    }
    const size_t scale = p3 ? fpga_p3_param_bytes(entries) : result_words * 16U;
    if (p3 && (group_blocks > 64U || scale > P3_BANK_BYTES)) return false;
    const size_t pairs      = (rows + 1U) / 2U;
    const size_t pair_words = (size_t) group_beats * 8U;
    if (pairs == 0U || pair_words == 0U || pairs > std::numeric_limits<size_t>::max() / pair_words ||
        pairs * pair_words > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return false;
    }
    const size_t payload = pairs * pair_words * sizeof(uint32_t);
    if (weight == 0U || weight != payload || weight > P2_PIPELINE_WEIGHT_SLOT_BYTES ||
        scale == 0U || scale > P2_PIPELINE_SCALE_SLOT_BYTES || scale > P2_PIPELINE_PL_SCALE_BYTES ||
        !range_fits(WEIGHT_BASE, weight, WEIGHT_BASE, WEIGHT_END) ||
        !range_fits(SPU_PARAM_BASE, scale, SPU_PARAM_BASE,
                    SPU_PARAM_BASE + (uint32_t) P2_PIPELINE_PL_SCALE_BYTES)) {
        return false;
    }
    *weight_bytes   = weight;
    *scale_bytes    = scale;
    *pair_count     = pairs;
    *words_per_pair = pair_words;
    *scale_entries  = entries;
    return true;
}

static bool fpga_p2_dma_pipeline_slot_ranges(uint32_t weight_src_off,
                                             uint32_t scale_src_off,
                                             size_t   weight_bytes,
                                             size_t   scale_bytes) {
    if (weight_src_off < WEIGHT_BASE || weight_src_off >= WEIGHT_END ||
        scale_src_off < SPU_PARAM_BASE || scale_src_off >= SPU_PARAM_END ||
        (weight_src_off - WEIGHT_BASE) / P2_PIPELINE_WEIGHT_SLOT_BYTES >= P2_PIPELINE_WEIGHT_SLOT_COUNT ||
        (scale_src_off - SPU_PARAM_BASE) / P2_PIPELINE_SCALE_SLOT_BYTES >= P2_PIPELINE_SCALE_SLOT_COUNT) {
        return false;
    }
    const uint32_t weight_slot = (weight_src_off - WEIGHT_BASE) / P2_PIPELINE_WEIGHT_SLOT_BYTES;
    const uint32_t scale_slot  = (scale_src_off - SPU_PARAM_BASE) / P2_PIPELINE_SCALE_SLOT_BYTES;
    const uint32_t weight_slot_base = WEIGHT_BASE + weight_slot * P2_PIPELINE_WEIGHT_SLOT_BYTES;
    const uint32_t scale_slot_base  = SPU_PARAM_BASE + scale_slot * P2_PIPELINE_SCALE_SLOT_BYTES;
    return weight_src_off == weight_slot_base && scale_src_off == scale_slot_base &&
           weight_bytes > 0U && weight_bytes <= P2_PIPELINE_WEIGHT_SLOT_BYTES &&
           scale_bytes > 0U && scale_bytes <= P2_PIPELINE_SCALE_SLOT_BYTES &&
           range_fits(weight_src_off, weight_bytes, weight_slot_base, weight_slot_base + P2_PIPELINE_WEIGHT_SLOT_BYTES) &&
           range_fits(scale_src_off, scale_bytes, scale_slot_base, scale_slot_base + P2_PIPELINE_SCALE_SLOT_BYTES);
}

// ACT_BASE is shared by both banks: write it only after the previous ACT DMA has completed.
static bool fpga_p2_dma_pipeline_prepare_activation(fpga_tile_job_t & job, fpga_stage_totals_t * totals) {
    if (!job.act_group || job.group_blocks <= 0 || job.group_beats <= 0 ||
        !range_fits(ACT_BASE, job.act_bytes, ACT_BASE, ACT_END) || !ddr_range_fits(ACT_BASE, job.act_bytes)) {
        return false;
    }
    const long long prep0 = now_us();
    if (job.event_prep_begin_us == 0) {
        job.event_prep_begin_us = monotonic_now_us();
    }
    for (int gb = 0; gb < job.group_blocks; ++gb) {
        const block_q8_0_t & act = job.act_group[gb];
        for (int beat = 0; beat < VPU_BLOCK_BEATS; ++beat) {
            const uint32_t word_index = (uint32_t) gb * (uint32_t) VPU_BLOCK_BEATS + (uint32_t) beat;
            ddr_write_i8x16(ACT_BASE + word_index * 16U, act.qs + beat * VPU_NUM_LANES);
        }
    }
    mmio_fence();
    job.event_prep_done_us = monotonic_now_us();
    const long long elapsed = now_us() - prep0;
    if (totals) {
        totals->prep_act_pack_us += elapsed;
        totals->prep_us += elapsed;
    }
    return true;
}

// Scale entries for row pairs [begin, end) of a tile with `rows` rows.
static size_t fpga_p2_pack_helper_scale_entries(size_t begin, size_t end, size_t rows, size_t group_blocks) {
    return (std::min(end * 2U, rows) - begin * 2U) * group_blocks;
}

// Splits pair_count into 3 contiguous ranges, or 2 when there are fewer than 3 pairs.
static int fpga_p2_pack_helper_split(size_t pair_count, int helpers, size_t begin[3], size_t end[3]) {
    const int h = (helpers == 3 && pair_count >= 3U) ? 3 : 2;
    begin[0] = 0U;
    if (h == 2) {
        begin[1] = pair_count / 2U;
        begin[2] = pair_count;
    } else {
        begin[1] = pair_count / 3U;
        begin[2] = (2U * pair_count) / 3U;
    }
    end[0] = begin[1];
    end[1] = h == 2 ? pair_count : begin[2];
    end[2] = pair_count;
    return h;
}

static bool fpga_p2_dma_pipeline_admit(fpga_p2_dma_pipeline_lookahead_t & lookahead,
                                       const struct ggml_tensor *         src0,
                                       const void *                       weight_data_base,
                                       const block_q8_0_t *               act_group,
                                       int64_t                            row0,
                                       int                                rows,
                                       int64_t                            k_block0,
                                       int                                group_blocks,
                                       int64_t                            col,
                                       uint32_t                           tile_id,
                                       int                                bank,
                                       fpga_stage_totals_t *              totals,
                                       uint32_t                           weight_src_off,
                                       uint32_t                           scale_src_off) {
    if (lookahead.valid || lookahead.worker_submitted || lookahead.worker1_submitted ||
        lookahead.worker2_submitted || !g_p2_pack_dma_pipeline_enabled || !src0 ||
        !weight_data_base || !act_group || rows <= 0 || group_blocks <= 0 || row0 < 0 || k_block0 < 0 || col < 0 ||
        !ddr_is_mapped()) {
        return false;
    }
    if ((size_t) group_blocks > (size_t) INT_MAX / (size_t) VPU_BLOCK_BEATS ||
        (src0->ne[1] < 0 || (uint64_t) row0 > (uint64_t) src0->ne[1] ||
         (uint64_t) rows > (uint64_t) src0->ne[1] - (uint64_t) row0) ||
        (src0->ne[0] < 0 || (src0->ne[0] % VPU_QK8_0) != 0 ||
         (uint64_t) k_block0 > (uint64_t) (src0->ne[0] / VPU_QK8_0) ||
         (uint64_t) group_blocks > (uint64_t) (src0->ne[0] / VPU_QK8_0) - (uint64_t) k_block0)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    size_t    weight_bytes   = 0U;
    size_t    scale_bytes    = 0U;
    size_t    pair_count     = 0U;
    size_t    words_per_pair = 0U;
    size_t    scale_entries  = 0U;
    const int group_beats    = group_blocks * VPU_BLOCK_BEATS;
    if (!fpga_p2_dma_pipeline_geometry((size_t) rows, (size_t) group_blocks, group_beats, &weight_bytes, &scale_bytes,
                                       &pair_count, &words_per_pair, &scale_entries, g_p3_matmul_active) ||
        pair_count < 2U || !fpga_p2_dma_pipeline_slot_ranges(weight_src_off, scale_src_off, weight_bytes, scale_bytes) ||
        !ddr_range_fits(weight_src_off, weight_bytes) || !ddr_range_fits(scale_src_off, scale_bytes)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    fpga_p2_scale_shape_t scale_shape = {
        scale_entries, (scale_entries + VPU_RESULT_PACK_LANES - 1U) / VPU_RESULT_PACK_LANES, scale_bytes,
        ((scale_entries + VPU_RESULT_PACK_LANES - 1U) / VPU_RESULT_PACK_LANES) * VPU_RESULT_PACK_LANES - scale_entries};
    const bool scale_shape_ok = g_p3_matmul_active ?
        fpga_p3_checked_scale_shape(rows, group_blocks, &scale_shape.entries, &scale_shape.bytes) :
        fpga_p2_checked_scale_shape(rows, group_blocks, (uint32_t) scale_entries, (uint32_t) scale_shape.words,
                                   scale_bytes, scale_src_off, &scale_shape);
    if (!scale_shape_ok || scale_shape.bytes != scale_bytes) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    const uint32_t resident_slot = fpga_p2_residency_lookup(src0, row0, rows, k_block0, group_blocks, group_beats);
    if (resident_slot == P2_WEIGHT_RESIDENCY_INVALID_SLOT ||
        (resident_slot != P2_WEIGHT_RESIDENCY_NO_SLOT && !g_p3_matmul_active)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }

    fpga_p2_dma_pipeline_lookahead_t candidate = {};
    candidate.valid                  = true;
    candidate.generation             = 0U;
    candidate.source_epoch           = g_p2_weight_residency_epoch;
    candidate.pair_count             = pair_count;
    {
        size_t begin[3], end[3];
        candidate.helper_count       = fpga_p2_pack_helper_split(pair_count, P2_PACK_HELPERS, begin, end);
        candidate.helper_pair_begin  = begin[0];
        candidate.helper1_pair_begin = begin[1];
        candidate.helper2_pair_begin = begin[2];
    }
    candidate.words_per_pair         = words_per_pair;
    candidate.expected_words         = pair_count * words_per_pair;
    candidate.expected_scale_entries = scale_entries;
    candidate.totals                 = totals;
    candidate.weight_data_base       = weight_data_base;
    candidate.weight_words           = ddr_checked_u32_ptr(weight_src_off, weight_bytes);
    candidate.scale_words            = ddr_checked_u32_ptr(scale_src_off, scale_bytes);

    fpga_tile_job_t & job    = candidate.job;
    job                      = {};
    job.bank                 = bank & 1;
    job.job_id               = fpga_next_job_id();
    job.tile_id              = tile_id;
    job.tensor_id            = fpga_tensor_id_from_ptr(src0);
    job.row0                 = row0;
    job.rows                 = rows;
    job.k_block0             = k_block0;
    job.group_blocks         = group_blocks;
    job.group_beats          = group_blocks * VPU_BLOCK_BEATS;
    job.col                  = col;
    job.act_bytes            = (size_t) job.group_beats * 16U;
    job.weight_bytes         = weight_bytes;
    job.scale_bytes          = scale_bytes;
    job.spu_result_bytes     = (size_t) rows * 16U;
    job.result_bytes         = (size_t) scale_shape.words * 16U;
    job.result_values        = (uint32_t) scale_entries;
    job.result_words         = (uint32_t) scale_shape.words;
    job.scale_words          = (uint32_t) (scale_bytes / 16U);  // PARAM words; differs from result_words in P3
    job.p3_split_scale       = g_p3_matmul_active;
    job.scratch_bytes        = g_p3_matmul_active ? fpga_p3_scratch_bytes(group_blocks) : 0U;
    job.p3_act_group         = g_p3_matmul_active ? act_group : nullptr;
    job.p3_scratch_valid     = nullptr;
    job.weight_src_off       = weight_src_off;
    job.scale_src_off        = scale_src_off;
    job.p2_residency_slot    = P2_WEIGHT_RESIDENCY_NO_SLOT;
    job.act_group            = act_group;
    job.src0                 = src0;
    job.event_prep_begin_us  = monotonic_now_us();

    if (!range_fits(ACT_BASE, job.act_bytes, ACT_BASE, ACT_END) ||
        !range_fits(RESULT_BASE, (size_t) job.result_words * 16U, RESULT_BASE, RESULT_END) ||
        !range_fits(SPU_OUT_BASE, job.spu_result_bytes, SPU_OUT_BASE, SPU_OUT_END) ||
        !ddr_range_fits(ACT_BASE, job.act_bytes) ||
        !ddr_range_fits(RESULT_BASE, (size_t) job.result_words * 16U) ||
        !ddr_range_fits(SPU_OUT_BASE, job.spu_result_bytes)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }

    if (resident_slot != P2_WEIGHT_RESIDENCY_NO_SLOT) {
        // Packed WEIGHT and P3 SCALE already sit in the resident DDR range: no helper work.
        const fpga_p2_resident_tile_t & resident = g_p2_resident_tiles[resident_slot];
        job.weight_src_off     = resident.qs_off;
        job.scale_src_off      = resident.scale_off;
        job.p2_residency_hit   = true;
        job.p2_residency_slot  = resident_slot;
        job.p2_residency_epoch = resident.epoch;
        job.p2_residency_seal  = resident.seal;
        g_p2_residency_avoided_cpu_pack_bytes += (long long) weight_bytes;
        lookahead = candidate;
        ++g_p2_pack_dma_pipeline_eligible_jobs;
        return true;
    }

    const size_t h0_end       = candidate.helper1_pair_begin;
    const size_t helper_words = (h0_end - candidate.helper_pair_begin) * words_per_pair;
    const size_t helper_rows  = std::min(h0_end * 2U, (size_t) rows) - candidate.helper_pair_begin * 2U;
    if (helper_rows == 0U || helper_rows > std::numeric_limits<size_t>::max() / (size_t) group_blocks ||
        helper_words == 0U) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    uint64_t generation = 0U;
    if (!fpga_p2_pack_worker_next_generation(&generation, false)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    uint64_t generation1 = 0U;
    if (!fpga_p2_pack_worker_next_generation(&generation1, false, 1)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    uint64_t generation2 = 0U;
    if (candidate.helper_count == 3 && !fpga_p2_pack_worker_next_generation(&generation2, false, 2)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    fpga_p2_pack_worker_task_t task = {};
    task.src0                   = src0;
    task.weight_data_base       = weight_data_base;
    task.activation_data_base   = act_group;
    task.row0                   = row0;
    task.k_block0               = k_block0;
    task.rows                   = rows;
    task.group_blocks           = group_blocks;
    task.group_beats            = group_blocks * VPU_BLOCK_BEATS;
    task.pair_begin             = candidate.helper_pair_begin;
    task.pair_end               = h0_end;
    task.dst_words              = candidate.weight_words;
    task.expected_words         = helper_words;
    task.generation             = generation;
    task.scale_words            = candidate.scale_words;
    task.expected_scale_entries = fpga_p2_pack_helper_scale_entries(candidate.helper_pair_begin, h0_end, rows, group_blocks);
    task.fused_scale            = true;
    task.p3_scale               = job.p3_split_scale;
    task.p3_scale_halves        = reinterpret_cast<volatile uint16_t *>(candidate.scale_words);
    if (!fpga_p2_pack_worker_submit(task, false)) {
        ++g_p2_pack_dma_pipeline_rejected_jobs;
        return false;
    }
    {
        fpga_p2_pack_worker_task_t task1 = task;
        task1.pair_begin                 = candidate.helper1_pair_begin;
        task1.pair_end                   = candidate.helper_count == 3 ? candidate.helper2_pair_begin : pair_count;
        task1.expected_words             = (task1.pair_end - task1.pair_begin) * words_per_pair;
        task1.expected_scale_entries =
            fpga_p2_pack_helper_scale_entries(task1.pair_begin, task1.pair_end, rows, group_blocks);
        task1.generation = generation1;
        if (!fpga_p2_pack_worker_submit(task1, false, 1)) {
            size_t words = 0U, scales = 0U;
            long long service = 0, wait = 0;
            if (!fpga_p2_pack_worker_wait(generation, &words, &service, &wait, &scales)) {
                fpga_fatal("P2 DMA pipeline helper did not publish completion; refusing source-slot reuse");
            }
            ++g_p2_pack_dma_pipeline_rejected_jobs;
            return false;
        }
        candidate.generation1 = generation1;
        candidate.worker1_submitted = true;
    }
    if (candidate.helper_count == 3) {
        fpga_p2_pack_worker_task_t task2 = task;
        task2.pair_begin                 = candidate.helper2_pair_begin;
        task2.pair_end                   = pair_count;
        task2.expected_words             = (task2.pair_end - task2.pair_begin) * words_per_pair;
        task2.expected_scale_entries =
            fpga_p2_pack_helper_scale_entries(task2.pair_begin, task2.pair_end, rows, group_blocks);
        task2.generation = generation2;
        if (!fpga_p2_pack_worker_submit(task2, false, 2)) {
            for (int worker = 0; worker < 2; ++worker) {
                size_t words = 0U, scales = 0U;
                long long service = 0, wait = 0;
                if (!fpga_p2_pack_worker_wait(worker == 0 ? generation : generation1, &words, &service, &wait,
                                              &scales, nullptr, worker)) {
                    fpga_fatal("P2 DMA pipeline helper did not publish completion; refusing source-slot reuse");
                }
            }
            ++g_p2_pack_dma_pipeline_rejected_jobs;
            return false;
        }
        candidate.generation2 = generation2;
        candidate.worker2_submitted = true;
    }
    candidate.generation       = generation;
    candidate.worker_submitted = true;
    lookahead                  = candidate;
    ++g_p2_pack_dma_pipeline_eligible_jobs;
    return true;
}

static bool fpga_p2_dma_pipeline_consume(fpga_p2_dma_pipeline_lookahead_t & lookahead,
                                         fpga_tile_job_t &                  job,
                                         fpga_stage_totals_t *              totals,
                                         const struct ggml_tensor *         expected_src0,
                                         const void *                       expected_weight_data_base,
                                         int64_t                            expected_row0,
                                         int                                expected_rows,
                                         int64_t                            expected_k_block0,
                                         int                                expected_group_blocks,
                                         int64_t                            expected_col,
                                         uint32_t                           expected_tile_id) {
    if (!lookahead.valid || lookahead.consumed || lookahead.worker_submitted || lookahead.worker1_submitted ||
        lookahead.worker2_submitted || lookahead.totals != totals ||
        lookahead.source_epoch != g_p2_weight_residency_epoch || lookahead.job.src0 != expected_src0 ||
        lookahead.weight_data_base != expected_weight_data_base || lookahead.job.row0 != expected_row0 ||
        lookahead.job.rows != expected_rows || lookahead.job.k_block0 != expected_k_block0 ||
        lookahead.job.group_blocks != expected_group_blocks || lookahead.job.col != expected_col ||
        lookahead.job.tile_id != expected_tile_id || lookahead.job.weight_src_off == 0U ||
        lookahead.job.scale_src_off == 0U || lookahead.job.bank != (int) (expected_tile_id & 1U) ||
        !(lookahead.job.p2_residency_hit ?
              fpga_p2_residency_job_still_valid(lookahead.job) :
              fpga_p2_dma_pipeline_slot_ranges(lookahead.job.weight_src_off, lookahead.job.scale_src_off,
                                               lookahead.job.weight_bytes, lookahead.job.scale_bytes))) {
        return false;
    }
    job                = lookahead.job;
    lookahead.consumed = true;
    lookahead.valid    = false;
    ++g_p2_pack_dma_pipeline_consumed_jobs;
    return true;
}

static bool fpga_p2_dma_pipeline_finalize(fpga_p2_dma_pipeline_lookahead_t & lookahead) {
    if (lookahead.valid && !lookahead.consumed && lookahead.job.p2_residency_hit) {
        return !lookahead.worker_submitted && !lookahead.worker1_submitted && !lookahead.worker2_submitted;
    }
    if (lookahead.helper_count == 3 && !lookahead.worker2_submitted) return false;
    if (!lookahead.worker1_submitted) return false;
    if (!lookahead.valid || lookahead.consumed || !lookahead.worker_submitted) {
        return !lookahead.valid || lookahead.consumed;
    }
    const long long finalize0 = now_us();
    fpga_dma_profile_finalize_begin();
    const long long finalize_mono0 = monotonic_now_us();

    size_t    helper_words               = 0U;
    size_t    helper_scales              = 0U;
    long long helper_wait                = 0;
    long long helper_publication_mono_us = 0;
    if (!fpga_p2_pack_worker_wait(lookahead.generation, &helper_words, &lookahead.helper_service_us, &helper_wait,
                                  &helper_scales, &helper_publication_mono_us)) {
        return false;
    }
    lookahead.worker_submitted = false;
    size_t    h1_words = 0U, h1_scales = 0U;
    long long h1_wait = 0, h1_pub = 0;
    if (!fpga_p2_pack_worker_wait(lookahead.generation1, &h1_words, &lookahead.helper1_service_us, &h1_wait,
                                  &h1_scales, &h1_pub, 1)) {
        return false;
    }
    lookahead.worker1_submitted = false;
    size_t    h2_words = 0U, h2_scales = 0U;
    long long h2_wait = 0, h2_pub = 0;
    if (lookahead.helper_count == 3) {
        if (!fpga_p2_pack_worker_wait(lookahead.generation2, &h2_words, &lookahead.helper2_service_us, &h2_wait,
                                      &h2_scales, &h2_pub, 2)) {
            return false;
        }
        lookahead.worker2_submitted = false;
    }
    const int    rows   = lookahead.job.rows;
    const int    gb     = lookahead.job.group_blocks;
    const size_t h0_end = lookahead.helper1_pair_begin;
    const size_t h1_end = lookahead.helper_count == 3 ? lookahead.helper2_pair_begin : lookahead.pair_count;
    if (helper_words != (h0_end - lookahead.helper_pair_begin) * lookahead.words_per_pair ||
        helper_scales != fpga_p2_pack_helper_scale_entries(lookahead.helper_pair_begin, h0_end, rows, gb)) {
        return false;
    }
    if (h1_words != (h1_end - lookahead.helper1_pair_begin) * lookahead.words_per_pair ||
        h1_scales != fpga_p2_pack_helper_scale_entries(lookahead.helper1_pair_begin, h1_end, rows, gb)) {
        return false;
    }
    if (lookahead.helper_count == 3 &&
        (h2_words != (lookahead.pair_count - lookahead.helper2_pair_begin) * lookahead.words_per_pair ||
         h2_scales != fpga_p2_pack_helper_scale_entries(lookahead.helper2_pair_begin, lookahead.pair_count, rows, gb))) {
        return false;
    }
    if (helper_scales > lookahead.expected_scale_entries ||
        h1_scales > lookahead.expected_scale_entries - helper_scales ||
        h2_scales > lookahead.expected_scale_entries - helper_scales - h1_scales ||
        helper_scales + h1_scales + h2_scales != lookahead.expected_scale_entries) {
        return false;
    }
    const long long helper_service_total =
        lookahead.helper_service_us + lookahead.helper1_service_us + lookahead.helper2_service_us;
    const long long helper_wait_total = helper_wait + h1_wait + h2_wait;
    helper_publication_mono_us        = std::max(helper_publication_mono_us, std::max(h1_pub, h2_pub));
    // Zero the unused tail of the scale slot (P3: u16 entries, P2: u32 entries).
    if (lookahead.job.p3_split_scale) {
        const size_t half_capacity = lookahead.job.scale_bytes / sizeof(uint16_t);
        if (lookahead.expected_scale_entries > half_capacity) return false;
        volatile uint16_t * halves = reinterpret_cast<volatile uint16_t *>(lookahead.scale_words);
        for (size_t i = lookahead.expected_scale_entries; i < half_capacity; ++i) halves[i] = 0U;
    } else {
        const size_t scale_capacity_entries = lookahead.job.scale_bytes / sizeof(uint32_t);
        if (lookahead.expected_scale_entries > scale_capacity_entries) {
            return false;
        }
        for (size_t linear = lookahead.expected_scale_entries; linear < scale_capacity_entries; ++linear) {
            lookahead.scale_words[linear] = 0U;
        }
    }
    mmio_fence();
    g_p2_pack_dma_pipeline_helper_us += helper_service_total;
    ++g_p2_pack_offload_jobs;
    g_p2_pack_offload_helper_us[0] += lookahead.helper_service_us;
    g_p2_pack_offload_helper_us[1] += lookahead.helper1_service_us;
    g_p2_pack_offload_helper_us[2] += lookahead.helper2_service_us;
    g_p2_pack_offload_helper_bytes[0] += (uint64_t) helper_words * sizeof(uint32_t);
    g_p2_pack_offload_helper_bytes[1] += (uint64_t) h1_words * sizeof(uint32_t);
    g_p2_pack_offload_helper_bytes[2] += (uint64_t) h2_words * sizeof(uint32_t);
    g_p2_pack_offload_finalize_wait_us += helper_wait_total;
    if (helper_wait_total >= 0 && g_p2_pack_dma_pipeline_helper_wait_us <= LLONG_MAX - helper_wait_total) {
        g_p2_pack_dma_pipeline_helper_wait_us += helper_wait_total;
    }
    if (finalize_mono0 > 0 && helper_publication_mono_us > 0 && finalize_mono0 > helper_publication_mono_us) {
        const long long publication_lead_us = finalize_mono0 - helper_publication_mono_us;
        if (publication_lead_us > 0 &&
            g_p2_pack_dma_pipeline_helper_publication_lead_us <= LLONG_MAX - publication_lead_us) {
            g_p2_pack_dma_pipeline_helper_publication_lead_us += publication_lead_us;
            ++g_p2_pack_dma_pipeline_helper_early_completions;
        }
    }
    if (lookahead.totals) {
        lookahead.totals->prep_us += now_us() - finalize0;  // helper work overlaps DMA; count only this wait
    }
    fpga_dma_profile_finalize_end(0, helper_wait_total, helper_service_total, 0, 0);
    return true;
}

static void fpga_host_offload_configure() {
    if (g_p2_pack_workers[0].created || g_p2_pack_workers[1].created || g_p2_pack_workers[2].created) {
        fpga_fatal("Host I/O policy cannot change while pack helpers exist");
    }
    const auto flag = [](const char * name) {
        const char * value = getenv(name);
        if (!value || strcmp(value, "0") == 0) return false;
        if (strcmp(value, "1") == 0) return true;
        fpga_fatal("%s must be 0 or 1", name);
        return false;
    };
    g_p2_cycle_phases_enabled          = flag("FPGA_P2_CYCLE_PHASES");
    g_p2_weight_prefetch_jobs          = 0;
    g_p2_weight_prefetch_consumed      = 0;
    g_p2_weight_prefetch_bytes         = 0;
    g_p2_weight_prefetch_dma_us        = 0;
    g_p2_weight_prefetch_skip_geometry = 0;
    g_p2_weight_prefetch_restarts      = 0;
    g_p2_weight_prefetch_hook_reads    = 0;
    g_p2_weight_prefetch_late_reads    = 0;
    g_p2_weight_prefetch_partial_reads = 0;
    g_zdma_lean_setup_desc             = 0;
    g_zdma_chain_jobs                  = 0;
    g_zdma_chain_segments              = 0;
    g_zdma_chain_scale_prefetched      = 0;
    g_zdma_chain_scale_consumed        = 0;
    g_zdma_chain_bytes                 = 0;
    g_zdma_chain_total_byte_errors     = 0;
    g_dual_transfers                   = 0;
    g_dual_ch1_tail_us                 = 0;
    g_dual_even_bytes                  = 0;
    g_dual_odd_bytes                   = 0;
    g_dual_was_enabled                 = false;
    for (uint32_t & v : g_dual_hw_final) v = 0U;
    g_p2_cycle_count                   = 0;
    for (int i = 0; i < P2CP_COUNT; ++i) g_p2_cycle_us[i] = 0;
    fpga_q8_pack_set_pair_stores(k_fpga_pair_mem_ops);
    g_p2_pack_offload_jobs = 0;
    for (int i = 0; i < 3; ++i) {
        g_p2_pack_offload_helper_us[i]    = 0;
        g_p2_pack_offload_helper_bytes[i] = 0;
    }
    g_p2_pack_offload_finalize_wait_us = 0;
    g_p2_wait_spin_hits = 0;
    g_p2_wait_sleeps = 0;
    LOGI("HOST_IO_CONFIG fixed=taskH pack_helpers=%d hook_read_rows=%d stp=%d ldp=%d cycle_phases=%d",
         P2_PACK_HELPERS, P2_HOOK_READ_ROWS, k_fpga_pair_mem_ops ? 1 : 0, k_fpga_pair_mem_ops ? 1 : 0,
         g_p2_cycle_phases_enabled ? 1 : 0);
}

static bool fpga_prepare_q8_tile_job(fpga_tile_job_t &                 job,
                                     const struct ggml_tensor *        src0,
                                     const void *                      weight_data_base,
                                     const block_q8_0_t *              act_group,
                                     int64_t                           row0,
                                     int                               rows,
                                     int64_t                           k_block0,
                                     int                               group_blocks,
                                     int64_t                           col,
                                     uint32_t                          tile_id,
                                     int                               bank,
                                     fpga_stage_totals_t *             totals,
                                     fpga_prompt_weight_staging_t *    staging,
                                     uint32_t                          weight_stage_off,
                                     uint32_t                          scale_stage_off) {
    const bool reuse_direct_weight = staging && staging->valid &&
        staging->src0 == src0 && staging->data == weight_data_base && staging->ddr == g_ddr &&
        staging->row0 == row0 && staging->rows == rows && staging->k_block0 == k_block0 &&
        staging->group_blocks == group_blocks && staging->epoch == g_p2_weight_residency_epoch &&
        staging->weight_off == weight_stage_off && staging->scale_off == scale_stage_off;
    if (staging) {
        staging->valid = false;  // revalidated only after a successful pack
    }
    if (rows <= 0 || rows > g_vpu_max_rows || group_blocks <= 0) {
        LOGE("unsupported DMA-to-IP tiling case: rows=%d max_rows=%d group_blocks=%d", rows, g_vpu_max_rows,
             group_blocks);
        return false;
    }

    const int group_beats = group_blocks * VPU_BLOCK_BEATS;
    if (group_beats > g_vpu_max_beats) {
        LOGE("unsupported DMA-to-IP tiling case: group_beats=%d max_beats=%d", group_beats, g_vpu_max_beats);
        return false;
    }

    const uint32_t result_values = (uint32_t) rows * (uint32_t) group_blocks;
    const uint32_t result_words  = (result_values + (uint32_t) VPU_RESULT_PACK_LANES - 1U) / (uint32_t) VPU_RESULT_PACK_LANES;
    if (result_words > (uint32_t) g_packed_q8_result_words) {
        LOGE("unsupported DMA-to-IP tiling case: result_words=%u cap=%d", result_words, g_packed_q8_result_words);
        return false;
    }

    const size_t act_bytes        = (size_t) group_beats * 16U;
    const size_t weight_bytes     = weight_window_bytes_for_rows(rows, group_beats);
    const size_t result_bytes     = (size_t) result_words * 16U;
    const size_t scale_bytes      = g_p3_matmul_active ? fpga_p3_param_bytes(result_values) : (size_t) result_words * 16U;
    const size_t spu_result_bytes = (size_t) rows * 16U;
    if (!range_fits(ACT_BASE, act_bytes, ACT_BASE, ACT_END) ||
        !range_fits(WEIGHT_BASE, weight_bytes, WEIGHT_BASE, WEIGHT_END) ||
        !range_fits(RESULT_BASE, result_bytes, RESULT_BASE, RESULT_END) ||
        !range_fits(SPU_OUT_BASE, spu_result_bytes, SPU_OUT_BASE, SPU_OUT_END) ||
        !ddr_range_fits(ACT_BASE, act_bytes) || !ddr_range_fits(WEIGHT_BASE, weight_bytes) ||
        !ddr_range_fits(RESULT_BASE, result_bytes) ||
        !ddr_range_fits(SPU_OUT_BASE, spu_result_bytes)) {
        LOGE(
            "unsupported DMA-to-IP tiling case: window overflow act=%zu weight=%zu result=%zu scale=%zu spu_out=%zu "
            "ddr_size=0x%zx",
            act_bytes, weight_bytes, result_bytes, scale_bytes, spu_result_bytes, g_ddr_map_size);
        return false;
    }

    job                  = {};
    job.bank             = bank & 1;
    job.job_id           = fpga_next_job_id();
    job.tile_id          = tile_id;
    job.tensor_id        = fpga_tensor_id_from_ptr(src0);
    job.row0             = row0;
    job.rows             = rows;
    job.k_block0         = k_block0;
    job.group_blocks     = group_blocks;
    job.group_beats      = group_beats;
    job.col              = col;
    job.act_bytes        = act_bytes;
    job.weight_bytes     = weight_bytes;
    job.scale_bytes      = scale_bytes;
    job.spu_result_bytes = spu_result_bytes;
    job.result_bytes     = result_bytes;
    job.result_values    = result_values;
    job.result_words      = result_words;
    job.scale_words       = (uint32_t) (scale_bytes / 16U);  // PARAM words; differs from result_words in P3
    job.p3_split_scale    = g_p3_matmul_active;
    job.scratch_bytes     = g_p3_matmul_active ? fpga_p3_scratch_bytes(group_blocks) : 0U;
    job.p3_act_group      = g_p3_matmul_active ? act_group : nullptr;
    job.p3_scratch_valid  = nullptr;
    job.weight_src_off    = weight_stage_off;
    job.scale_src_off     = scale_stage_off;
    job.p2_residency_slot = P2_WEIGHT_RESIDENCY_NO_SLOT;
    job.act_group         = act_group;
    job.src0              = src0;

    if (!range_fits(scale_stage_off, scale_bytes, SPU_PARAM_BASE, SPU_PARAM_END) ||
        !ddr_range_fits(scale_stage_off, scale_bytes)) {
        LOGE("P2 scale source window rejected off=0x%08x bytes=%zu action=no_dma", scale_stage_off, scale_bytes);
        return false;
    }

    fpga_p2_scale_shape_t scale_shape = {};
    const bool scale_shape_ok = job.p3_split_scale ?
        fpga_p3_checked_scale_shape(rows, group_blocks, &scale_shape.entries, &scale_shape.bytes) :
        fpga_p2_checked_scale_shape(rows, group_blocks, job.result_values, job.result_words, job.scale_bytes,
                                   scale_stage_off, &scale_shape);
    if (job.p3_split_scale) scale_shape.words = scale_shape.bytes / 16U;
    if (!scale_shape_ok || scale_shape.bytes != job.scale_bytes) {
        LOGE(
            "P2 scale shape rejected job=%u tile=%u rows=%d group_blocks=%d result_values=%u result_words=%u "
            "scale_bytes=%zu spu_param=0x%08x action=no_write_no_dma_no_start",
            job.job_id, job.tile_id, rows, group_blocks, job.result_values, job.result_words, job.scale_bytes,
            scale_stage_off);
        return false;
    }
    volatile uint32_t * const scale_words = ddr_checked_u32_ptr(scale_stage_off, job.scale_bytes);

    // Prepare touches DDR staging only. Descriptor registers are not banked, so they are
    // written at submit, after the previous job is retired.
    const long long prep0       = now_us();
    const long long event_prep0 = monotonic_now_us();
    job.event_prep_begin_us     = event_prep0;

    const long long weight_select0 = now_us();
    const uint32_t residency_slot =
        g_p2_weight_residency_enabled ?
            fpga_p2_residency_lookup(src0, row0, rows, k_block0, group_blocks, group_beats) :
            P2_WEIGHT_RESIDENCY_NO_SLOT;
    if (residency_slot == P2_WEIGHT_RESIDENCY_INVALID_SLOT) {
        LOGE("P2_RESIDENCY_HOST_METADATA_FAIL job=%u tile=%u action=no_dma_no_start_no_direct_stage", job.job_id,
             job.tile_id);
        return false;
    }
    if (residency_slot != P2_WEIGHT_RESIDENCY_NO_SLOT) {
        const fpga_p2_resident_tile_t & resident = g_p2_resident_tiles[residency_slot];
        const size_t resident_scale_bytes = (size_t) rows * (size_t) group_blocks * sizeof(uint16_t);
        if (!fpga_p2_residency_identity_matches(resident, src0, row0, rows, k_block0, group_blocks, group_beats,
                                                weight_bytes, resident_scale_bytes)) {
            fpga_p2_residency_poison_slot(residency_slot, "prepare_host_metadata_mismatch");
            LOGE("P2_RESIDENCY_HOST_METADATA_FAIL job=%u tile=%u slot=%u action=no_dma_no_start", job.job_id,
                 job.tile_id, residency_slot);
            return false;
        }
        job.weight_src_off     = resident.qs_off;
        // P3 PARAM holds weight scales only, so the resident copy is the DMA source.
        // P2 prompt entries also carry the activation scale and stay in staging.
        if (job.p3_split_scale) job.scale_src_off = resident.scale_off;
        job.p2_residency_hit   = true;
        job.p2_residency_slot  = residency_slot;
        job.p2_residency_epoch = resident.epoch;
        job.p2_residency_seal  = resident.seal;
    }

    const long long weight_select_us = now_us() - weight_select0;
    if (totals) {
        totals->prep_weight_select_us += weight_select_us;
    }

    const bool      direct_source       = !job.p2_residency_hit;
    const bool      direct_reused       = direct_source && reuse_direct_weight && staging->bytes == weight_bytes;
    bool            fused_direct_pack   = false;
    const long long direct_weight_pack0 = direct_source && !direct_reused ? now_us() : 0;
    if (direct_source && !direct_reused) {
        size_t       direct_payload_bytes = 0;
        const size_t pair_count       = ((size_t) rows + 1U) / 2U;
        const size_t group_beats_size = (size_t) group_beats;
        if (pair_count > (size_t) INT_MAX / 2U || group_beats_size > std::numeric_limits<size_t>::max() / pair_count ||
            pair_count * group_beats_size > std::numeric_limits<size_t>::max() / 32U ||
            row0 < 0 || row0 > INT64_MAX - (int64_t) rows || k_block0 < 0 || k_block0 > INT64_MAX - (int64_t) group_blocks ||
            !fpga_weight_layout_payload_bytes(rows, group_beats, &direct_payload_bytes) ||
            direct_payload_bytes != weight_bytes || direct_payload_bytes != job.weight_bytes ||
            direct_payload_bytes != pair_count * group_beats_size * 32U ||
            direct_payload_bytes > (size_t) UINT32_MAX - (size_t) weight_stage_off ||
            !range_fits(weight_stage_off, direct_payload_bytes, WEIGHT_BASE, WEIGHT_END) ||
            !ddr_range_fits(weight_stage_off, direct_payload_bytes) ||
            direct_payload_bytes > UINT64_MAX - g_p2_residency_direct_weight_pack_bytes) {
            LOGE(
                "P2 direct WEIGHT pack precondition failed job=%u tile=%u rows=%d group_beats=%d payload=%zu "
                "weight_bytes=%zu job_weight_bytes=%zu pair_count=%zu ddr_size=0x%zx action=no_write_no_dma_no_start",
                job.job_id, job.tile_id, rows, group_beats, direct_payload_bytes, weight_bytes, job.weight_bytes,
                pair_count, g_ddr_map_size);
            return false;
        }

        volatile uint32_t * direct_weight_words = ddr_checked_u32_ptr(weight_stage_off, direct_payload_bytes);
        const size_t words_per_pair = group_beats_size * 8U;
        const size_t expected_words = direct_payload_bytes / sizeof(uint32_t);
        if (words_per_pair == 0U || pair_count > std::numeric_limits<size_t>::max() / words_per_pair ||
            pair_count * words_per_pair != expected_words) {
            fpga_fatal(
                "P2 direct WEIGHT pair-range arithmetic failed job=%u tile=%u pair_count=%zu group_beats=%d "
                "words_per_pair=%zu expected_words=%zu action=no_dma_no_start",
                job.job_id, job.tile_id, pair_count, group_beats, words_per_pair, expected_words);
        }

        size_t     written_words     = 0U;
        const bool use_parallel_pack = pair_count >= 2U && direct_payload_bytes >= FPGA_P2_PACK_PARALLEL_MIN_BYTES;
        if (use_parallel_pack && job.p3_split_scale && pair_count >= 4U) {
            if (direct_payload_bytes > UINT64_MAX - g_p2_pack_parallel_bytes) {
                fpga_fatal("P2 first-tile 4-way pack byte counter overflow job=%u tile=%u payload=%zu "
                           "action=no_write_no_dma_no_start", job.job_id, job.tile_id, direct_payload_bytes);
            }
            const long long dispatch0 = now_us();
            size_t part_begin[4];
            size_t part_end[4];
            for (int part = 0; part < 4; ++part) {
                part_begin[part] = (pair_count * (size_t) part) / 4U;
                part_end[part]   = (pair_count * (size_t) (part + 1)) / 4U;
            }
            volatile uint16_t * scale_halves = reinterpret_cast<volatile uint16_t *>(scale_words);
            uint64_t generation[3] = { 0U, 0U, 0U };
            fused_direct_pack = true;
            for (int worker = 0; worker < 3; ++worker) {
                const int part = worker + 1;
                if (!fpga_p2_pack_worker_next_generation(&generation[worker], true, worker)) {
                    fpga_fatal("P2 first-tile helper %d is unavailable before pack job=%u tile=%u "
                               "action=no_write_no_dma_no_start", worker, job.job_id, job.tile_id);
                }
                fpga_p2_pack_worker_task_t task = {
                    src0, weight_data_base, row0, k_block0, rows, group_blocks, group_beats,
                    part_begin[part], part_end[part], direct_weight_words,
                    (part_end[part] - part_begin[part]) * words_per_pair, generation[worker],
                };
                task.activation_data_base   = act_group;
                task.scale_words            = scale_words;
                task.expected_scale_entries = fpga_p2_pack_helper_scale_entries(
                    part_begin[part], part_end[part], (size_t) rows, (size_t) group_blocks);
                task.fused_scale            = true;
                task.p3_scale               = true;
                task.p3_scale_halves        = scale_halves;
                if (!fpga_p2_pack_worker_submit(task, true, worker)) {
                    fpga_fatal("P2 first-tile helper %d submit failed job=%u tile=%u generation=%llu "
                               "action=no_write_no_dma_no_start", worker, job.job_id, job.tile_id,
                               (unsigned long long) generation[worker]);
                }
            }
            const long long main_pack0 = now_us();
            g_pack_detail[PACK_DISPATCH] += main_pack0 - dispatch0;
            size_t     main_words         = 0U;
            size_t     main_scale_entries = 0U;
            const bool main_ok = fpga_pack_direct_weight_p3scale_pair_range(
                direct_weight_words, scale_halves, src0, weight_data_base, row0, k_block0, rows, group_blocks,
                group_beats, part_begin[0], part_end[0], true, &main_words, &main_scale_entries);
            const long long main_pack_end = now_us();
            const long long main_pack_us  = main_pack_end - main_pack0;
            mmio_fence();
            g_pack_detail[PACK_FENCE] += now_us() - main_pack_end;
            size_t    helper_words_sum   = 0U;
            size_t    helper_scales_sum  = 0U;
            long long helper_service_sum = 0;
            long long caller_wait_sum    = 0;
            bool      helpers_ok         = true;
            for (int worker = 0; worker < 3; ++worker) {
                const int part    = worker + 1;
                size_t    words   = 0U;
                size_t    scales  = 0U;
                long long service = 0;
                long long wait    = 0;
                const bool ok = fpga_p2_pack_worker_wait(generation[worker], &words, &service, &wait, &scales,
                                                         nullptr, worker);
                helpers_ok = helpers_ok && ok &&
                             words == (part_end[part] - part_begin[part]) * words_per_pair &&
                             scales == fpga_p2_pack_helper_scale_entries(part_begin[part], part_end[part],
                                                                         (size_t) rows, (size_t) group_blocks);
                helper_words_sum += words;
                helper_scales_sum += scales;
                helper_service_sum += service;
                caller_wait_sum += wait;
            }
            if (!main_ok || !helpers_ok || main_words != part_end[0] * words_per_pair ||
                main_scale_entries != fpga_p2_pack_helper_scale_entries(0U, part_end[0], (size_t) rows,
                                                                        (size_t) group_blocks) ||
                main_words + helper_words_sum != expected_words ||
                main_scale_entries + helper_scales_sum != (size_t) rows * (size_t) group_blocks) {
                fpga_fatal("P2 first-tile 4-way pack completion mismatch job=%u tile=%u main_ok=%d helpers_ok=%d "
                           "main_words=%zu helper_words=%zu expected_words=%zu main_scales=%zu helper_scales=%zu "
                           "action=no_dma_no_start",
                           job.job_id, job.tile_id, main_ok ? 1 : 0, helpers_ok ? 1 : 0, main_words,
                           helper_words_sum, expected_words, main_scale_entries, helper_scales_sum);
            }
            written_words = main_words + helper_words_sum;
            g_p2_pack_parallel_jobs++;
            g_p2_pack_parallel_bytes += (uint64_t) direct_payload_bytes;
            g_p2_pack_main_us += main_pack_us;
            g_p2_pack_helper_service_us += helper_service_sum;
            g_p2_pack_caller_wait_us += caller_wait_sum;
            g_pack_detail[PACK_MAIN] += main_pack_us;
            g_pack_detail[PACK_WAIT] += caller_wait_sum;
            g_pack_detail[PACK_HELPER] += helper_service_sum;
            g_pack_detail[PACK_PARALLEL_JOBS]++;
            g_p2_pack_fused_jobs++;
            g_p2_pack_fused_scale_entries += (long long) (main_scale_entries + helper_scales_sum);
            g_p2_first_tile_4way_jobs++;
        } else if (use_parallel_pack) {
            const long long dispatch0         = now_us();
            const size_t    main_pair_end     = pair_count / 2U;
            const size_t    helper_words      = (pair_count - main_pair_end) * words_per_pair;
            const size_t    main_scale_rows   = main_pair_end * 2U;
            const size_t    helper_scale_rows = (size_t) rows - main_scale_rows;
            if (main_scale_rows > (size_t) rows ||
                main_scale_rows > std::numeric_limits<size_t>::max() / (size_t) group_blocks ||
                helper_scale_rows > std::numeric_limits<size_t>::max() / (size_t) group_blocks) {
                fpga_fatal(
                    "P2 direct WEIGHT+SCALE parallel split arithmetic failed job=%u tile=%u rows=%d pairs=%zu "
                    "split=%zu action=no_write_no_dma_no_start",
                    job.job_id, job.tile_id, rows, pair_count, main_pair_end);
            }
            const size_t expected_main_scale_entries   = main_scale_rows * (size_t) group_blocks;
            const size_t expected_helper_scale_entries = helper_scale_rows * (size_t) group_blocks;
            if (main_pair_end == 0U || helper_words == 0U || direct_payload_bytes > UINT64_MAX - g_p2_pack_parallel_bytes) {
                fpga_fatal(
                    "P2 direct WEIGHT parallel split precondition failed job=%u tile=%u pairs=%zu split=%zu "
                    "payload=%zu action=no_dma_no_start",
                    job.job_id, job.tile_id, pair_count, main_pair_end, direct_payload_bytes);
            }
            uint64_t generation = 0U;
            if (!fpga_p2_pack_worker_next_generation(&generation)) {
                fpga_fatal(
                    "P2 direct WEIGHT helper is unavailable before pack job=%u tile=%u action=no_write_no_dma_no_start",
                    job.job_id, job.tile_id);
            }
            fpga_p2_pack_worker_task_t task = {
                src0, weight_data_base, row0, k_block0, rows, group_blocks, group_beats,
                main_pair_end, pair_count, direct_weight_words, helper_words, generation,
            };
            task.activation_data_base   = act_group;
            task.scale_words            = scale_words;
            task.expected_scale_entries = expected_helper_scale_entries;
            task.fused_scale            = true;  // this branch only runs for direct_source && !direct_reused
            task.p3_scale               = job.p3_split_scale;
            task.p3_scale_halves        = reinterpret_cast<volatile uint16_t *>(scale_words);
            fused_direct_pack           = true;
            if (!fpga_p2_pack_worker_submit(task)) {
                fpga_fatal(
                    "P2 direct WEIGHT helper submit failed job=%u tile=%u generation=%llu "
                    "action=no_write_no_dma_no_start",
                    job.job_id, job.tile_id, (unsigned long long) generation);
            }

            const long long main_pack0 = now_us();
            g_pack_detail[PACK_DISPATCH] += main_pack0 - dispatch0;
            size_t main_words         = 0U;
            size_t main_scale_entries = 0U;
            const bool main_ok =
                job.p3_split_scale ?
                    fpga_pack_direct_weight_p3scale_pair_range(
                        direct_weight_words, reinterpret_cast<volatile uint16_t *>(scale_words), src0, weight_data_base,
                        row0, k_block0, rows, group_blocks, group_beats, 0U, main_pair_end, true, &main_words,
                        &main_scale_entries) :
                    fpga_pack_direct_weight_scale_pair_range(
                        direct_weight_words, scale_words, src0, weight_data_base, act_group, row0, k_block0, rows,
                        group_blocks, group_beats, 0U, main_pair_end, true, &main_words, &main_scale_entries);
            const long long main_pack_end = now_us();
            const long long main_pack_us  = main_pack_end - main_pack0;
            mmio_fence();
            g_pack_detail[PACK_FENCE] += now_us() - main_pack_end;
            size_t     helper_written_words = 0U;
            size_t     helper_scale_entries = 0U;
            long long  helper_service_us    = 0;
            long long  caller_wait_us       = 0;
            const bool helper_ok = fpga_p2_pack_worker_wait(generation, &helper_written_words, &helper_service_us,
                                                            &caller_wait_us, &helper_scale_entries);
            if (!main_ok || !helper_ok || main_words != main_pair_end * words_per_pair ||
                helper_written_words != helper_words || main_words > expected_words ||
                helper_written_words > expected_words - main_words ||
                main_scale_entries != expected_main_scale_entries ||
                helper_scale_entries != expected_helper_scale_entries) {
                fpga_fatal(
                    "P2 direct WEIGHT+SCALE parallel pack completion mismatch job=%u tile=%u generation=%llu "
                    "fused=%d main_ok=%d helper_ok=%d main_words=%zu helper_words=%zu expected_main=%zu "
                    "expected_helper=%zu main_scale_entries=%zu helper_scale_entries=%zu expected_main_scale=%zu "
                    "expected_helper_scale=%zu action=no_dma_no_start",
                    job.job_id, job.tile_id, (unsigned long long) generation, fused_direct_pack ? 1 : 0,
                    main_ok ? 1 : 0, helper_ok ? 1 : 0, main_words, helper_written_words,
                    main_pair_end * words_per_pair, helper_words, main_scale_entries, helper_scale_entries,
                    expected_main_scale_entries, expected_helper_scale_entries);
            }
            written_words = main_words + helper_written_words;
            g_p2_pack_parallel_jobs++;
            g_p2_pack_parallel_bytes += (uint64_t) direct_payload_bytes;
            g_p2_pack_main_us += main_pack_us;
            g_p2_pack_helper_service_us += helper_service_us;
            g_p2_pack_caller_wait_us += caller_wait_us;
            g_pack_detail[PACK_MAIN] += main_pack_us;
            g_pack_detail[PACK_WAIT] += caller_wait_us;
            g_pack_detail[PACK_HELPER] += helper_service_us;
            g_pack_detail[PACK_PARALLEL_JOBS]++;
            g_p2_pack_fused_jobs++;
            g_p2_pack_fused_scale_entries += (long long) (main_scale_entries + helper_scale_entries);
        } else {
            g_p2_pack_serial_threshold_skips++;
            const long long serial0 = now_us();
            if (!fpga_pack_direct_weight_pair_range(direct_weight_words, src0, weight_data_base, row0, k_block0,
                                                     rows, group_blocks, group_beats, 0U, pair_count, true,
                                                     &written_words)) {
                fpga_fatal(
                    "P2 direct WEIGHT serial pair-range pack failed job=%u tile=%u action=no_dma_no_start",
                    job.job_id, job.tile_id);
            }
            g_pack_detail[PACK_SERIAL] += now_us() - serial0;
            g_pack_detail[PACK_SERIAL_JOBS]++;
        }
        if (written_words != expected_words) {
            fpga_fatal(
                "P2 direct WEIGHT pack word count mismatch job=%u tile=%u written_words=%zu expected_words=%zu "
                "action=no_dma_no_start",
                job.job_id, job.tile_id, written_words, expected_words);
        }
        g_p2_residency_direct_weight_pack_bytes += (uint64_t) direct_payload_bytes;
    }
    if (direct_weight_pack0 != 0) {
        const long long direct_weight_pack_us = now_us() - direct_weight_pack0;
        g_p2_residency_direct_weight_pack_us += direct_weight_pack_us;
        g_pack_detail[PACK_TOTAL] += direct_weight_pack_us;
        if (totals) {
            totals->prep_direct_weight_pack_us += direct_weight_pack_us;
        }
        if (fused_direct_pack) {
            g_p2_pack_fused_us += direct_weight_pack_us;
        }
    } else if (job.p2_residency_hit) {
        g_p2_residency_avoided_cpu_pack_bytes += (long long) job.weight_bytes;
    }

    // For fused jobs the scales are already written; this timer covers only padding and fences.
    const long long     scale_pack0      = now_us();
    volatile uint32_t * scale_out        = scale_words;
    const auto          store_scale_pair = [](volatile uint32_t * dst, uint32_t first, uint32_t second) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        *reinterpret_cast<volatile uint64_t *>(dst) =
            static_cast<uint64_t>(first) | (static_cast<uint64_t>(second) << 32U);
#else
        dst[0] = first;
        dst[1] = second;
#endif
    };
    const bool resident_p3_scale = job.p2_residency_hit && job.p3_split_scale;
    if (!fused_direct_pack && !resident_p3_scale) {
        for (int row = 0; row < rows; ++row) {
            const block_q8_0_t * weight_row =
                weight_block_from_base(src0, weight_data_base, row0 + row, k_block0);
            if (job.p3_split_scale) {
                uint16_t row_buf[64];
                for (int gb = 0; gb < group_blocks; ++gb) row_buf[gb] = (uint16_t) weight_row[gb].d;
                fpga_p3_store_scale_row(reinterpret_cast<volatile uint16_t *>(scale_words) + (size_t) row * group_blocks,
                                        row_buf, group_blocks);
                continue;
            }
            int gb = 0;
            if ((reinterpret_cast<uintptr_t>(scale_out) & 7U) != 0U) {
                *scale_out++ = fpga_p2_pack_scale_entry((uint16_t) act_group[gb].d, (uint16_t) weight_row[gb].d);
                ++gb;
            }
            for (; gb + 1 < group_blocks; gb += 2) {
                const uint32_t first = fpga_p2_pack_scale_entry((uint16_t) act_group[gb].d, (uint16_t) weight_row[gb].d);
                const uint32_t second = fpga_p2_pack_scale_entry((uint16_t) act_group[gb + 1].d, (uint16_t) weight_row[gb + 1].d);
                store_scale_pair(scale_out, first, second);
                scale_out += 2;
            }
            if (gb < group_blocks) {
                *scale_out++ = fpga_p2_pack_scale_entry((uint16_t) act_group[gb].d, (uint16_t) weight_row[gb].d);
            }
        }
    }
    if (resident_p3_scale) {
        // Scale and its zero padding were written once by the residency builder.
    } else if (job.p3_split_scale) {
        volatile uint16_t * halves = reinterpret_cast<volatile uint16_t *>(scale_words);
        for (size_t i = scale_shape.entries; i < job.scale_bytes / sizeof(uint16_t); ++i) halves[i] = 0U;
    } else {
        for (size_t linear = scale_shape.entries;
             linear < scale_shape.words * (size_t) VPU_RESULT_PACK_LANES;
             ++linear) {
            scale_words[linear] = 0U;
        }
    }
    mmio_fence();

    const long long scale_pack_us = now_us() - scale_pack0;
    if (totals) {
        totals->prep_scale_pack_us += scale_pack_us;
    }
    if (job.p2_residency_hit) {
        g_p2_residency_resident_param_us += scale_pack_us;
    }

    const long long act_pack0 = now_us();
    for (int gb = 0; gb < group_blocks && !g_act_held; ++gb) {
        const block_q8_0_t & act = act_group[gb];
        for (int beat = 0; beat < VPU_BLOCK_BEATS; ++beat) {
            const uint32_t word_index = (uint32_t) gb * (uint32_t) VPU_BLOCK_BEATS + (uint32_t) beat;
            ddr_write_i8x16(ACT_BASE + word_index * 16U, act.qs + beat * VPU_NUM_LANES);
        }
    }

    mmio_fence();
    const long long act_pack_us = now_us() - act_pack0;
    job.event_prep_done_us      = monotonic_now_us();

    if (totals) {
        totals->prep_act_pack_us += act_pack_us;
        totals->prep_us += now_us() - prep0;
        if (!job.p2_residency_hit) {
            totals->weight_cache_misses++;
        }
    }
    if (staging && direct_source) {
        staging->src0         = src0;
        staging->data         = weight_data_base;
        staging->ddr          = g_ddr;
        staging->row0         = row0;
        staging->rows         = rows;
        staging->k_block0     = k_block0;
        staging->group_blocks = group_blocks;
        staging->bytes        = weight_bytes;
        staging->epoch        = g_p2_weight_residency_epoch;
        staging->weight_off   = job.weight_src_off;
        staging->scale_off    = job.scale_src_off;
        staging->valid        = true;
    }
    return true;
}

static bool fpga_p2_scale_layout_case(int rows, int group_blocks) {
    const size_t          entries = (size_t) rows * (size_t) group_blocks;
    const size_t          words   = (entries + (size_t) VPU_RESULT_PACK_LANES - 1U) / (size_t) VPU_RESULT_PACK_LANES;
    const size_t          bytes   = words * 16U;
    fpga_p2_scale_shape_t shape   = {};
    if (!fpga_p2_checked_scale_shape(rows, group_blocks, (uint32_t) entries, (uint32_t) words, bytes, SPU_PARAM_BASE,
                                     &shape)) {
        return false;
    }

    static constexpr size_t   guard_words = 4U;
    static constexpr uint32_t sentinel    = 0xA55AA55AU;
    std::vector<uint32_t> words_with_guards(guard_words + shape.words * (size_t) VPU_RESULT_PACK_LANES + guard_words,
                                            sentinel);
    uint32_t * const packed = words_with_guards.data() + guard_words;
    for (size_t linear = 0; linear < shape.entries; ++linear) {
        const uint16_t activation_scale = (uint16_t) (0x1000U | ((uint32_t) linear & 0x0FFFU));
        const uint16_t weight_scale     = (uint16_t) (0xA000U | ((uint32_t) linear & 0x0FFFU));
        packed[linear] = fpga_p2_pack_scale_entry(activation_scale, weight_scale);
    }
    for (size_t linear = shape.entries; linear < shape.words * (size_t) VPU_RESULT_PACK_LANES; ++linear) {
        packed[linear] = 0U;
    }

    for (size_t i = 0; i < guard_words; ++i) {
        if (words_with_guards[i] != sentinel ||
            words_with_guards[guard_words + shape.words * (size_t) VPU_RESULT_PACK_LANES + i] != sentinel) {
            return false;
        }
    }
    for (size_t linear = 0; linear < shape.entries; ++linear) {
        const uint16_t activation_scale = (uint16_t) (0x1000U | ((uint32_t) linear & 0x0FFFU));
        const uint16_t weight_scale     = (uint16_t) (0xA000U | ((uint32_t) linear & 0x0FFFU));
        const uint32_t expected         = fpga_p2_pack_scale_entry(activation_scale, weight_scale);
        const uint32_t actual           = packed[linear];
        if (actual != expected || (uint16_t) actual != activation_scale ||
            (uint16_t) (actual >> 16) != weight_scale) {
            return false;
        }
    }
    for (size_t linear = shape.entries; linear < shape.words * (size_t) VPU_RESULT_PACK_LANES; ++linear) {
        if (packed[linear] != 0U) {
            return false;
        }
    }
    return true;
}

static bool fpga_p2_scale_layout_self_test(void) {
    static constexpr int cases[][2] = {
        {1, 4}, {1, 1}, {1, 2}, {1, 3}, {3, 5}, {2, 6}, {7, 5}, {256, 64},
    };
    for (const auto & test_case : cases) {
        if (!fpga_p2_scale_layout_case(test_case[0], test_case[1])) {
            return false;
        }
    }

    // Invalid shapes must be rejected without touching the output.
    fpga_p2_scale_shape_t rejected = {17U, 19U, 23U, 29U};
    const bool rejected_shape =
        !fpga_p2_checked_scale_shape(0, 4, 0U, 0U, 0U, SPU_PARAM_BASE, &rejected) &&
        !fpga_p2_checked_scale_shape(1, 3, 3U, 1U, 32U, SPU_PARAM_BASE, &rejected) &&
        !fpga_p2_checked_scale_shape(1, 4, 4U, 2U, 16U, SPU_PARAM_BASE, &rejected) &&
        !fpga_p2_checked_scale_shape(1, 4, 3U, 1U, 16U, SPU_PARAM_BASE, &rejected) &&
        !fpga_p2_checked_scale_shape(1, 4, 4U, 1U, 16U, SPU_PARAM_BASE + 4U, &rejected);
    return rejected_shape && rejected.entries == 17U && rejected.words == 19U && rejected.bytes == 23U &&
           rejected.tail_entries == 29U;
}

static bool fpga_i8x16_le_pack_self_test(void) {
    static const int8_t lanes[VPU_NUM_LANES] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    };
    static constexpr uint32_t expected_words[4] = {
        0x03020100U,
        0x07060504U,
        0x0b0a0908U,
        0x0f0e0d0cU,
    };
    for (size_t word = 0; word < 4U; ++word) {
        const uint32_t actual = ddr_pack_i8x4_le(lanes + word * 4U);
        if (actual != expected_words[word]) {
            LOGE("P2_LAYOUT_SELFTEST_FAIL reason=i8x16_le_pack word=%zu actual=0x%08x expected=0x%08x", word,
                 actual, expected_words[word]);
            return false;
        }
    }
    return true;
}

static bool fpga_weight_layout_host_self_test(void) {
    if (!fpga_i8x16_le_pack_self_test()) {
        return false;
    }
    static const int k_rows[]  = {1, 2, 3, 255, 256};
    static const int k_beats[] = {1, 2, 64, 128};
    for (const int rows : k_rows) {
        for (const int group_beats : k_beats) {
            size_t payload_words = 0;
            size_t payload_bytes = 0;
            if (!fpga_weight_layout_payload_words(rows, group_beats, &payload_words) ||
                !fpga_weight_layout_payload_bytes(rows, group_beats, &payload_bytes) ||
                payload_words > std::numeric_limits<size_t>::max() / 16U ||
                payload_bytes != payload_words * 16U) {
                LOGE("P2_LAYOUT_SELFTEST_FAIL reason=payload_size rows=%d group_beats=%d", rows, group_beats);
                return false;
            }
            std::vector<uint8_t> seen(payload_words, 0U);
            for (int row = 0; row < rows; ++row) {
                for (int beat = 0; beat < group_beats; ++beat) {
                    size_t index = 0;
                    const size_t expected = (((size_t) row >> 1U) * (size_t) group_beats + (size_t) beat) * 2U +
                                            ((size_t) row & 1U);
                    if (!fpga_weight_layout_word_index(rows, group_beats, row, beat, &index) || index != expected ||
                        index >= payload_words || seen[index] != 0U) {
                        LOGE("P2_LAYOUT_SELFTEST_FAIL reason=logical_mapping rows=%d group_beats=%d row=%d beat=%d index=%zu expected=%zu",
                             rows, group_beats, row, beat, index, expected);
                        return false;
                    }
                    seen[index] = 1U;
                }
            }
            if ((rows & 1) != 0) {
                for (int beat = 0; beat < group_beats; ++beat) {
                    size_t index = 0;
                    if (!fpga_weight_layout_word_index(rows, group_beats, rows, beat, &index) || index >= payload_words ||
                        seen[index] != 0U) {
                        LOGE("P2_LAYOUT_SELFTEST_FAIL reason=padded_companion rows=%d group_beats=%d beat=%d index=%zu",
                             rows, group_beats, beat, index);
                        return false;
                    }
                    seen[index] = 2U;
                }
            }
            for (size_t index = 0; index < payload_words; ++index) {
                if (seen[index] == 0U) {
                    LOGE("P2_LAYOUT_SELFTEST_FAIL reason=hole rows=%d group_beats=%d index=%zu words=%zu", rows,
                         group_beats, index, payload_words);
                    return false;
                }
            }

            // The index-mapped emission must match a direct pair-major emission byte for byte.
            const size_t logical_words = (size_t) rows * (size_t) group_beats;
            if (logical_words > std::numeric_limits<size_t>::max() / 16U) {
                LOGE("P2_LAYOUT_SELFTEST_FAIL reason=logical_source_overflow rows=%d group_beats=%d", rows,
                     group_beats);
                return false;
            }
            std::vector<uint8_t> logical_source(logical_words * 16U);
            std::vector<uint8_t> legacy_emission(payload_bytes, 0xA5U);
            std::vector<uint8_t> pair_major_emission(payload_bytes, 0xA5U);
            for (size_t word = 0; word < logical_words; ++word) {
                for (size_t lane = 0; lane < 16U; ++lane) {
                    logical_source[word * 16U + lane] = (uint8_t) ((word * 37U + lane * 13U + 1U) & 0xffU);
                }
            }
            for (int row = 0; row < rows; ++row) {
                for (int beat = 0; beat < group_beats; ++beat) {
                    size_t word = 0;
                    if (!fpga_weight_layout_word_index(rows, group_beats, row, beat, &word)) {
                        LOGE("P2_LAYOUT_SELFTEST_FAIL reason=legacy_emission_offset rows=%d group_beats=%d row=%d beat=%d",
                             rows, group_beats, row, beat);
                        return false;
                    }
                    memcpy(legacy_emission.data() + word * 16U,
                           logical_source.data() + ((size_t) row * (size_t) group_beats + (size_t) beat) * 16U,
                           16U);
                }
            }
            if ((rows & 1) != 0) {
                for (int beat = 0; beat < group_beats; ++beat) {
                    size_t word = 0;
                    if (!fpga_weight_layout_word_index(rows, group_beats, rows, beat, &word)) {
                        LOGE("P2_LAYOUT_SELFTEST_FAIL reason=legacy_zero_companion_offset rows=%d group_beats=%d beat=%d",
                             rows, group_beats, beat);
                        return false;
                    }
                    memset(legacy_emission.data() + word * 16U, 0, 16U);
                }
            }
            const size_t pair_count = ((size_t) rows + 1U) / 2U;
            for (size_t pair = 0; pair < pair_count; ++pair) {
                const size_t even_row = pair * 2U;
                const size_t odd_row  = even_row + 1U;
                for (size_t beat = 0; beat < (size_t) group_beats; ++beat) {
                    const size_t off = (pair * (size_t) group_beats + beat) * 32U;
                    memcpy(pair_major_emission.data() + off,
                           logical_source.data() + (even_row * (size_t) group_beats + beat) * 16U, 16U);
                    if (odd_row < (size_t) rows) {
                        memcpy(pair_major_emission.data() + off + 16U,
                               logical_source.data() + (odd_row * (size_t) group_beats + beat) * 16U, 16U);
                    } else {
                        memset(pair_major_emission.data() + off + 16U, 0, 16U);
                    }
                }
            }
            if (legacy_emission != pair_major_emission) {
                LOGE("P2_LAYOUT_SELFTEST_FAIL reason=pair_major_byte_mismatch rows=%d group_beats=%d", rows,
                     group_beats);
                return false;
            }
        }
    }
    LOGI(
        "P2 LAYOUT SELFTEST PASS\n"
        "  Bố trí dữ liệu = xen kẽ theo cặp có đệm | Số trường hợp = 20\n"
        "  Các word i8x16 little endian = 03020100,07060504,0b0a0908,0f0e0d0c\n"
        "  Quy tắc xuất dữ liệu = hàng logic theo pair major, đệm zero cho hàng lẻ\n"
        "  Công thức ánh xạ = index=((row>>1)*group_beats+beat)*2+(row&1)");
    return true;
}

// Checks the split (even pairs, then odd pairs) packer output against the dual-port beat index.
static bool fpga_dual_weight_layout_self_test_run(void) {
    static const int k_rows[]   = {1, 2, 3, 5, 255, 256};
    static const int k_blocks[] = {1, 54, 64};
    for (const int rows : k_rows) {
        for (const int group_blocks : k_blocks) {
            const int    group_beats = group_blocks * VPU_BLOCK_BEATS;
            const size_t P           = ((size_t) rows + 1U) / 2U;
            const size_t pair_bytes  = (size_t) group_beats * 32U;
            const size_t even_bytes  = ((P + 1U) / 2U) * pair_bytes;
            const size_t total_bytes = P * pair_bytes;
            const size_t total_words = total_bytes / sizeof(uint32_t);

            std::vector<block_q8_0_t> src((size_t) rows * (size_t) group_blocks);
            for (int row = 0; row < rows; ++row) {
                for (int block = 0; block < group_blocks; ++block) {
                    block_q8_0_t & b = src[(size_t) row * (size_t) group_blocks + (size_t) block];
                    b.d = 0;
                    for (int l = 0; l < VPU_QK8_0; ++l) {
                        b.qs[l] = (int8_t) ((row * 131 + block * 17 + l * 7 + 3) & 0xFF);
                    }
                }
            }
            ggml_tensor t = {};
            t.nb[1] = (size_t) group_blocks * sizeof(block_q8_0_t);

            std::vector<uint32_t> split_words(total_words, 0xA5A5A5A5U);
            std::vector<uint32_t> p3_words(total_words, 0x5A5A5A5AU);
            std::vector<uint16_t> p3_scale((size_t) rows * (size_t) group_blocks, 0U);
            size_t w0 = 0, w1 = 0, w2 = 0, s2 = 0;
            if (!fpga_pack_direct_weight_pair_range(split_words.data(), &t, src.data(), 0, 0, rows, group_blocks,
                                                    group_beats, 0U, P / 2U, false, &w0) ||
                !fpga_pack_direct_weight_pair_range(split_words.data(), &t, src.data(), 0, 0, rows, group_blocks,
                                                    group_beats, P / 2U, P, false, &w1) ||
                !fpga_pack_direct_weight_p3scale_pair_range(p3_words.data(), p3_scale.data(), &t, src.data(), 0, 0,
                                                            rows, group_blocks, group_beats, 0U, P, false, &w2,
                                                            &s2) ||
                w0 + w1 != total_words || w2 != total_words) {
                LOGE("DUAL_LAYOUT_SELFTEST_FAIL reason=pack rows=%d group_blocks=%d", rows, group_blocks);
                return false;
            }
            const uint8_t * const split_bytes = reinterpret_cast<const uint8_t *>(split_words.data());
            if (memcmp(split_bytes, p3_words.data(), total_bytes) != 0) {
                LOGE("DUAL_LAYOUT_SELFTEST_FAIL reason=packer_mismatch rows=%d group_blocks=%d", rows, group_blocks);
                return false;
            }
            static const uint8_t zero16[16] = {};
            for (size_t r = 0; r < 2U * P; ++r) {
                for (size_t b = 0; b < (size_t) group_beats; ++b) {
                    const size_t P_r  = r >> 1U;
                    const size_t q    = P_r >> 1U;
                    const size_t i    = (q * (size_t) group_beats + b) * 2U + (r & 1U);
                    const size_t base = (P_r & 1U) ? even_bytes : 0U;
                    const uint8_t * want = zero16;
                    if (r < (size_t) rows) {
                        want = reinterpret_cast<const uint8_t *>(src[r * (size_t) group_blocks + (b >> 1U)].qs) +
                               (b & 1U) * 16U;
                    }
                    if (i * 16U >= DUAL_WINDOW_BYTES || base + i * 16U + 16U > total_bytes ||
                        memcmp(split_bytes + base + i * 16U, want, 16U) != 0) {
                        LOGE("DUAL_LAYOUT_SELFTEST_FAIL reason=beat rows=%d group_blocks=%d row=%zu beat=%zu index=%zu",
                             rows, group_blocks, r, b, i);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static bool fpga_dual_weight_layout_self_test(void) {
    const bool saved = fpga_q8_pack_split_pairs_enabled();
    fpga_q8_pack_set_split_pairs(true);
    const bool ok = fpga_dual_weight_layout_self_test_run();
    fpga_q8_pack_set_split_pairs(saved);
    return ok;
}

// ===== 9. Residency =====

static uint64_t fpga_p2_residency_hash_mix(uint64_t hash, uint64_t value) {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    return hash;
}

static uint64_t fpga_p2_residency_key_hash(const struct ggml_tensor * src0,
                                           int64_t                    row0,
                                           int                        rows,
                                           int64_t                    k_block0,
                                           int                        group_blocks,
                                           int                        group_beats,
                                           size_t                     qs_bytes,
                                           size_t                     scale_bytes) {
    uint64_t hash = 0x84222325cbf29ce4ULL;
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) (uintptr_t) src0);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) (uintptr_t) src0->data);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) src0->type);
    hash = fpga_p2_residency_hash_mix(hash, P2_WEIGHT_RESIDENCY_LAYOUT_V2);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) row0);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) rows);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) k_block0);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) group_blocks);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) group_beats);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) qs_bytes);
    hash = fpga_p2_residency_hash_mix(hash, (uint64_t) scale_bytes);
    hash = fpga_p2_residency_hash_mix(hash, g_p2_weight_residency_epoch);
    hash = fpga_p2_residency_hash_mix(hash, g_stream_protocol_version);
    hash = fpga_p2_residency_hash_mix(hash, g_bitstream_id);
    hash = fpga_p2_residency_hash_mix(hash, g_p2_stream_abi_signature);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        hash = fpga_p2_residency_hash_mix(hash, (uint64_t) src0->ne[d]);
        hash = fpga_p2_residency_hash_mix(hash, (uint64_t) src0->nb[d]);
    }
    return hash;
}

static size_t fpga_p2_residency_bucket(uint64_t key_hash) {
    static_assert((P2_WEIGHT_RESIDENCY_INDEX_BUCKETS & (P2_WEIGHT_RESIDENCY_INDEX_BUCKETS - 1U)) == 0U,
                  "P2 residency index bucket count must be a power of two");
    return (size_t) key_hash & (P2_WEIGHT_RESIDENCY_INDEX_BUCKETS - 1U);
}

static uint32_t fpga_p2_residency_metadata_seal(uint32_t tile_seal,
                                                size_t   scale_count,
                                                uint64_t validated_epoch) {
    uint64_t mix = (uint64_t) tile_seal << 32U;
    mix = fpga_p2_residency_hash_mix(mix, (uint64_t) scale_count);
    mix = fpga_p2_residency_hash_mix(mix, validated_epoch);
    mix ^= 0x4d4554415343414cULL; // "METASCAL"
    uint32_t seal = (uint32_t) mix ^ (uint32_t) (mix >> 32U);
    return seal == 0U ? 1U : seal;
}

static bool fpga_p2_residency_align_up(size_t value, size_t alignment, size_t * out) {
    if (!out || alignment == 0U || (alignment & (alignment - 1U)) != 0U ||
        value > std::numeric_limits<size_t>::max() - (alignment - 1U)) {
        return false;
    }
    *out = (value + alignment - 1U) & ~(alignment - 1U);
    return true;
}

static bool fpga_p2_residency_range_end(uint32_t begin, size_t bytes, uint32_t limit, uint32_t * end) {
    if (!end || begin < WEIGHT_CACHE_BASE || begin > limit || bytes == 0U || bytes > UINT32_MAX) {
        return false;
    }
    const uint64_t end64 = (uint64_t) begin + (uint64_t) bytes;
    if (end64 > limit || end64 > P2_WEIGHT_RESIDENCY_END || end64 > DDR_REGION_SIZE) {
        return false;
    }
    *end = (uint32_t) end64;
    return true;
}

static bool fpga_p2_residency_host_metadata_shape_valid(const fpga_p2_resident_tile_t & tile) {
    return tile.sealed && !tile.poisoned && tile.scale_count != 0U &&
           tile.scale_count == tile.scale_bytes / sizeof(uint16_t);
}

// O(1) check: the DDR payload was verified by full readback when the tile was built.
static bool fpga_p2_residency_host_metadata_valid(const fpga_p2_resident_tile_t & tile) {
    return fpga_p2_residency_host_metadata_shape_valid(tile) && tile.metadata_validated_epoch != 0U &&
           tile.metadata_validated_epoch == tile.epoch &&
           tile.metadata_validated_epoch == g_p2_weight_residency_epoch && tile.metadata_seal != 0U &&
           tile.metadata_seal == fpga_p2_residency_metadata_seal(tile.seal, tile.scale_count,
                                                                 tile.metadata_validated_epoch);
}

static bool fpga_p2_residency_host_metadata_valid_timed(const fpga_p2_resident_tile_t & tile) {
    const long long validation0 = now_us();
    const bool valid = fpga_p2_residency_host_metadata_valid(tile);
    g_p2_residency_metadata_validate_us += now_us() - validation0;
    return valid;
}

static bool fpga_p2_residency_identity_matches(const fpga_p2_resident_tile_t & tile,
                                               const struct ggml_tensor *      src0,
                                               int64_t                         row0,
                                               int                             rows,
                                               int64_t                         k_block0,
                                               int                             group_blocks,
                                               int                             group_beats,
                                               size_t                          qs_bytes,
                                               size_t                          scale_bytes) {
    size_t qs_padded = 0;
    size_t scale_padded = 0;
    if (!fpga_p2_residency_align_up(qs_bytes, WEIGHT_CACHE_ALIGN, &qs_padded) ||
        !fpga_p2_residency_align_up(scale_bytes, WEIGHT_CACHE_ALIGN, &scale_padded) ||
        qs_padded > std::numeric_limits<size_t>::max() - scale_padded) {
        return false;
    }
    if (!tile.sealed || tile.poisoned || tile.tensor != src0 || tile.data != src0->data || tile.type != src0->type ||
        tile.layout_version != P2_WEIGHT_RESIDENCY_LAYOUT_V2 || tile.row0 != row0 || tile.rows != rows ||
        tile.k_block0 != k_block0 || tile.group_blocks != group_blocks || tile.group_beats != group_beats ||
        tile.qs_bytes != qs_bytes || tile.scale_bytes != scale_bytes || tile.epoch != g_p2_weight_residency_epoch ||
        tile.stream_protocol != g_stream_protocol_version || tile.bitstream_id != g_bitstream_id ||
        tile.p2_abi != g_p2_stream_abi_signature || tile.seal == 0U ||
        (tile.qs_off & (WEIGHT_CACHE_ALIGN - 1U)) != 0U || (tile.scale_off & (WEIGHT_CACHE_ALIGN - 1U)) != 0U ||
        (uint64_t) tile.scale_off != (uint64_t) tile.qs_off + qs_padded ||
        tile.allocation_bytes != qs_padded + scale_padded) {
        return false;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (tile.ne[d] != src0->ne[d] || tile.nb[d] != src0->nb[d]) {
            return false;
        }
    }
    const uint64_t phys_begin = DDR_BASE_PHYS + (uint64_t) tile.qs_off;
    const uint64_t phys_end = phys_begin + (uint64_t) tile.allocation_bytes;
    return tile.qs_off >= WEIGHT_CACHE_BASE && (uint64_t) tile.qs_off + tile.allocation_bytes <= P2_WEIGHT_RESIDENCY_END &&
           phys_begin >= DDR_BASE_PHYS && phys_end >= phys_begin && phys_end <= DDR_END_EXCLUSIVE &&
           tile.allocation_bytes != 0U && ddr_range_fits(tile.qs_off, tile.qs_bytes) &&
           ddr_range_fits(tile.scale_off, tile.scale_bytes);
}

static void fpga_p2_residency_poison_slot(uint32_t slot, const char * reason) {
    if (slot >= g_p2_resident_tiles.size()) {
        return;
    }
    fpga_p2_resident_tile_t & tile = g_p2_resident_tiles[slot];
    if (tile.sealed || tile.building || tile.enabled) {
        fpga_p2_residency_log("INVALIDATE", "slot=%u reason=%s epoch=%llu seal=0x%08x action=direct_stage_no_reuse",
                              slot, reason ? reason : "?", (unsigned long long) tile.epoch, tile.seal);
    }
    tile.sealed   = false;
    tile.building = false;
    tile.poisoned = true;
    g_p2_residency_host_metadata_invalidations++;
}

// Use aligned scalar device accesses; memcpy only moves ordinary local words.
// Prefix/tail bytes keep accesses bounded for unaligned or short spans.
static void fpga_p2_residency_store(volatile uint8_t * dst, const uint8_t * src, size_t bytes) {
    size_t i = 0;
#if defined(__aarch64__)
    if (((uintptr_t) dst & 15U) == 0U) {
        for (; bytes - i >= 32U; i += 32U) {
            __asm__ __volatile__("ldp q16, q17, [%1]\n\tstp q16, q17, [%0]"
                                 : : "r"(dst + i), "r"(src + i) : "v16", "v17", "memory");
        }
    }
#endif
    for (; i < bytes && ((uintptr_t) (dst + i) & 7U); ++i) dst[i] = src[i];
    for (; bytes - i >= sizeof(uint64_t); i += sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, src + i, sizeof(word));
        *reinterpret_cast<volatile uint64_t *>(dst + i) = word;
    }
    for (; i < bytes; ++i) dst[i] = src[i];
}

// Return the first mismatching byte, or bytes after exact whole-span readback.
static size_t fpga_p2_residency_mismatch(const volatile uint8_t * src, const uint8_t * expected,
                                        size_t bytes, uint8_t * actual) {
    size_t i = 0;
#if defined(__aarch64__)
    if (((uintptr_t) src & 15U) == 0U) {
        for (; bytes - i >= 32U; i += 32U) {
            alignas(16) uint8_t observed[32];
            __asm__ __volatile__("ldp q16, q17, [%1]\n\tstp q16, q17, [%0]"
                                 : : "r"(observed), "r"(src + i) : "v16", "v17", "memory");
            if (memcmp(observed, expected + i, sizeof(observed)) != 0) {
                size_t j = 0;
                while (observed[j] == expected[i + j]) ++j;
                *actual = observed[j];
                return i + j;
            }
        }
    }
#endif
    for (; i < bytes && ((uintptr_t) (src + i) & 7U); ++i) {
        *actual = src[i];
        if (*actual != expected[i]) return i;
    }
    for (; bytes - i >= sizeof(uint64_t); i += sizeof(uint64_t)) {
        const uint64_t word = *reinterpret_cast<const volatile uint64_t *>(src + i);
        uint64_t wanted;
        memcpy(&wanted, expected + i, sizeof(wanted));
        if (word != wanted) {
            uint8_t observed[sizeof(word)];
            memcpy(observed, &word, sizeof(word));
            for (size_t j = 0; j < sizeof(word); ++j) {
                if (observed[j] != expected[i + j]) {
                    *actual = observed[j];
                    return i + j;
                }
            }
        }
    }
    for (; i < bytes; ++i) {
        *actual = src[i];
        if (*actual != expected[i]) return i;
    }
    return bytes;
}

// Read-only: returns a sealed slot, NO_SLOT when the tile is not resident (caller packs to
// staging), or INVALID_SLOT when a matching entry fails its identity check (caller aborts).
static uint32_t fpga_p2_residency_lookup_impl(const struct ggml_tensor * src0,
                                              int64_t                    row0,
                                              int                        rows,
                                              int64_t                    k_block0,
                                              int                        group_blocks,
                                              int                        group_beats) {
    if (!g_p2_weight_residency_enabled) {
        return P2_WEIGHT_RESIDENCY_NO_SLOT;
    }
    const size_t qs_bytes    = weight_window_bytes_for_rows(rows, group_beats);
    const size_t scale_bytes = (size_t) rows * (size_t) group_blocks * sizeof(uint16_t);
    size_t qs_padded = 0;
    size_t scale_padded = 0;
    if (!fpga_p2_residency_align_up(qs_bytes, WEIGHT_CACHE_ALIGN, &qs_padded) ||
        !fpga_p2_residency_align_up(scale_bytes, WEIGHT_CACHE_ALIGN, &scale_padded) ||
        qs_padded > std::numeric_limits<size_t>::max() - scale_padded) {
        g_p2_residency_misses++;
        g_p2_residency_miss_alignment++;
        return P2_WEIGHT_RESIDENCY_NO_SLOT;
    }
    if (qs_bytes == 0U || scale_bytes == 0U) {
        g_p2_residency_misses++;
        g_p2_residency_miss_shape++;
        return P2_WEIGHT_RESIDENCY_NO_SLOT;
    }
    const uint64_t key_hash =
        fpga_p2_residency_key_hash(src0, row0, rows, k_block0, group_blocks, group_beats, qs_bytes, scale_bytes);
    const size_t bucket = fpga_p2_residency_bucket(key_hash);
    for (size_t probe = 0; probe < P2_WEIGHT_RESIDENCY_INDEX_MAX_PROBES; ++probe) {
        const size_t index_bucket = (bucket + probe) & (P2_WEIGHT_RESIDENCY_INDEX_BUCKETS - 1U);
        g_p2_residency_probe_count++;
        const uint32_t indexed_slot = g_p2_residency_index[index_bucket];
        if (indexed_slot == P2_WEIGHT_RESIDENCY_NO_SLOT) {
            g_p2_residency_misses++;
            return P2_WEIGHT_RESIDENCY_NO_SLOT;
        }
        if (indexed_slot >= g_p2_resident_tiles.size()) {
            g_p2_residency_misses++;
            g_p2_residency_miss_poison++;
            fpga_p2_residency_log("MISS", "reason=index_poison action=direct_stage bucket=%zu probe=%zu slot=%u",
                                  index_bucket, probe, indexed_slot);
            return P2_WEIGHT_RESIDENCY_NO_SLOT;
        }
        const fpga_p2_resident_tile_t & tile = g_p2_resident_tiles[indexed_slot];
        if (tile.poisoned || tile.building || !tile.sealed || !tile.enabled) {
            g_p2_residency_misses++;
            g_p2_residency_miss_poison++;
            g_p2_residency_host_metadata_invalidations++;
            fpga_p2_residency_log("MISS", "reason=poison_or_unsealed action=direct_stage bucket=%zu probe=%zu slot=%u",
                                  index_bucket, probe, indexed_slot);
            return P2_WEIGHT_RESIDENCY_NO_SLOT;
        }
        if (tile.key_hash != key_hash) {
            g_p2_residency_miss_collision++;
            continue;
        }
        if (tile.epoch != g_p2_weight_residency_epoch || tile.stream_protocol != g_stream_protocol_version ||
            tile.bitstream_id != g_bitstream_id || tile.p2_abi != g_p2_stream_abi_signature) {
            g_p2_residency_misses++;
            g_p2_residency_miss_stale++;
            fpga_p2_residency_log("MISS", "reason=index_stale_identity action=direct_stage bucket=%zu probe=%zu slot=%u",
                                  index_bucket, probe, indexed_slot);
            return P2_WEIGHT_RESIDENCY_NO_SLOT;
        }
        if (!fpga_p2_residency_host_metadata_valid_timed(tile)) {
            g_p2_residency_misses++;
            g_p2_residency_miss_mismatch++;
            fpga_p2_residency_poison_slot(indexed_slot, "metadata_seal_mismatch");
            fpga_p2_residency_log("MISS", "reason=metadata_seal_mismatch "
                                  "action=fail_closed_no_direct_stage bucket=%zu probe=%zu slot=%u",
                                  index_bucket, probe, indexed_slot);
            return P2_WEIGHT_RESIDENCY_INVALID_SLOT;
        }
        if (!fpga_p2_residency_identity_matches(tile, src0, row0, rows, k_block0, group_blocks, group_beats,
                                                qs_bytes, scale_bytes)) {
            g_p2_residency_misses++;
            g_p2_residency_miss_mismatch++;
            fpga_p2_residency_poison_slot(indexed_slot, "host_metadata_or_identity_mismatch");
            fpga_p2_residency_log("MISS", "reason=index_identity_mismatch action=fail_closed_no_direct_stage bucket=%zu probe=%zu slot=%u",
                                  index_bucket, probe, indexed_slot);
            return P2_WEIGHT_RESIDENCY_INVALID_SLOT;
        }
        g_p2_residency_hits++;
        g_p2_residency_host_metadata_hits++;
        return indexed_slot;
    }
    g_p2_residency_misses++;
    g_p2_residency_probe_exhausted++;
    return P2_WEIGHT_RESIDENCY_NO_SLOT;
}

static uint32_t fpga_p2_residency_lookup(const struct ggml_tensor * src0,
                                         int64_t                    row0,
                                         int                        rows,
                                         int64_t                    k_block0,
                                         int                        group_blocks,
                                         int                        group_beats) {
    const long long select0 = now_us();
    const uint32_t  slot    = fpga_p2_residency_lookup_impl(src0, row0, rows, k_block0, group_blocks, group_beats);
    g_p2_residency_select_us += now_us() - select0;
    return slot;
}

static bool fpga_p2_residency_hw_idle() {
    mmio_fence();
    const uint32_t status_before = vpu_rd32(REG_STATUS);
    const uint32_t bank_stat     = vpu_rd32(REG_BANK_STAT);
    const uint32_t slot_state    = vpu_rd32(REG_SLOT_STATE);
    const uint32_t desc_flags    = vpu_rd32(REG_DESC_FLAGS);
    const uint32_t status_after  = vpu_rd32(REG_STATUS);
    mmio_fence();
    return status_before == status_after && (status_before & STATUS_BUSY) == 0U &&
           (bank_stat & BANK_STAT_BUSY) == 0U &&
           slot_state == fpga_slot_state_word(0, FPGA_SLOT_FREE, FPGA_SLOT_FREE) && desc_flags == 0U &&
           zdma_wait_channel_disabled("P2_RESIDENCY", "before_build") &&
           wait_spu_stream_quiescent("P2 residency build", false);
}

// Packs one tile into the normal-RAM build buffers: main thread plus the three idle helpers.
static bool fpga_p2_residency_pack_ram(const struct ggml_tensor * src0, int64_t row0, int rows, int64_t k_block0,
                                       int group_blocks, int group_beats) {
    volatile uint32_t * const weight = reinterpret_cast<volatile uint32_t *>(g_p2_residency_build_weight);
    volatile uint16_t * const scale  = reinterpret_cast<volatile uint16_t *>(g_p2_residency_build_scale);
    const size_t pair_count     = ((size_t) rows + 1U) / 2U;
    const size_t words_per_pair = (size_t) group_beats * 8U;
    const int    parts          = pair_count >= 4U ? 4 : 1;
    uint64_t     generation[3]  = { 0U, 0U, 0U };
    const auto   part_at        = [&](int part) { return pair_count * (size_t) part / (size_t) parts; };
    for (int worker = 0; worker + 1 < parts; ++worker) {
        const size_t begin = part_at(worker + 1);
        const size_t end   = part_at(worker + 2);
        fpga_p2_pack_worker_task_t task = {};
        if (!fpga_p2_pack_worker_next_generation(&generation[worker], false, worker)) {
            fpga_fatal("P2 residency helper %d unavailable", worker);
        }
        task.src0                   = src0;
        task.weight_data_base       = src0->data;
        task.row0                   = row0;
        task.k_block0               = k_block0;
        task.rows                   = rows;
        task.group_blocks           = group_blocks;
        task.group_beats            = group_beats;
        task.pair_begin             = begin;
        task.pair_end               = end;
        task.dst_words              = weight;
        task.expected_words         = (end - begin) * words_per_pair;
        task.generation             = generation[worker];
        task.expected_scale_entries =
            fpga_p2_pack_helper_scale_entries(begin, end, (size_t) rows, (size_t) group_blocks);
        task.p3_scale               = true;
        task.p3_scale_halves        = scale;
        if (!fpga_p2_pack_worker_submit(task, false, worker)) {
            fpga_fatal("P2 residency helper %d submit failed", worker);
        }
    }
    size_t words = 0U, scales = 0U;
    bool   ok = fpga_pack_direct_weight_p3scale_pair_range(weight, scale, src0, src0->data, row0, k_block0, rows,
                                                           group_blocks, group_beats, 0U, part_at(1), true, &words,
                                                           &scales);
    for (int worker = 0; worker + 1 < parts; ++worker) {
        size_t    helper_words = 0U, helper_scales = 0U;
        long long service = 0, wait = 0;
        ok = fpga_p2_pack_worker_wait(generation[worker], &helper_words, &service, &wait, &helper_scales, nullptr,
                                      worker) && ok;
        words += helper_words;
        scales += helper_scales;
    }
    return ok && words == pair_count * words_per_pair && scales == (size_t) rows * (size_t) group_blocks;
}

// Printed to the terminal and the log before the first write into each new 16 MiB block,
// so a board freeze still shows the last address range that was about to be touched.
static void fpga_p2_residency_mark_blocks(uint32_t allocation_end) {
    constexpr uint32_t block = 16U * 1024U * 1024U;
    while (g_p2_residency_marked_end < allocation_end) {
        const uint64_t begin = DDR_BASE_PHYS + (uint64_t) g_p2_residency_marked_end;
        g_p2_residency_marked_end += block;
        const uint64_t end = DDR_BASE_PHYS + (uint64_t) g_p2_residency_marked_end;
        fprintf(stderr, "[P2_RESIDENCY] block phys=[0x%llx,0x%llx)\n", (unsigned long long) begin,
                (unsigned long long) end);
        fflush(stderr);
        fpga_p2_residency_log("BLOCK", "phys=[0x%llx,0x%llx) budget_mb=%lld", (unsigned long long) begin,
                              (unsigned long long) end, g_p2_weight_residency_budget_mb);
    }
}

// Builds one tile if it fits. Returns false only when building must stop for this process.
static bool fpga_p2_residency_build_tile(const struct ggml_tensor * src0, int64_t row0, int rows, int64_t k_block0,
                                         int group_blocks) {
    const int    group_beats = group_blocks * VPU_BLOCK_BEATS;
    const size_t qs_bytes    = weight_window_bytes_for_rows(rows, group_beats);
    const size_t scale_bytes = (size_t) rows * (size_t) group_blocks * sizeof(uint16_t);
    const size_t param_bytes = fpga_p3_param_bytes((size_t) rows * (size_t) group_blocks);
    size_t       qs_padded = 0U, scale_padded = 0U;
    if (qs_bytes == 0U || qs_bytes > sizeof(g_p2_residency_build_weight) || param_bytes == 0U ||
        param_bytes > sizeof(g_p2_residency_build_scale) ||
        !fpga_p2_residency_align_up(qs_bytes, WEIGHT_CACHE_ALIGN, &qs_padded) ||
        !fpga_p2_residency_align_up(scale_bytes, WEIGHT_CACHE_ALIGN, &scale_padded)) {
        g_p2_residency_miss_shape++;
        return true;
    }
    const uint32_t budget_end =
        WEIGHT_CACHE_BASE + (uint32_t) ((uint64_t) g_p2_weight_residency_budget_mb * 1024ULL * 1024ULL);
    uint32_t allocation_end = 0U;
    if (g_p2_residency_next_slot >= g_p2_resident_tiles.size() ||
        !fpga_p2_residency_range_end(g_p2_residency_next_off, qs_padded + scale_padded, budget_end,
                                     &allocation_end)) {
        g_p2_residency_miss_capacity++;
        return true;
    }
    const uint32_t qs_off    = g_p2_residency_next_off;
    const uint32_t scale_off = qs_off + (uint32_t) qs_padded;
    if (!ddr_range_fits(qs_off, qs_bytes) || !ddr_range_fits(scale_off, param_bytes)) {
        g_p2_residency_miss_range++;
        return true;
    }
    const uint64_t key_hash =
        fpga_p2_residency_key_hash(src0, row0, rows, k_block0, group_blocks, group_beats, qs_bytes, scale_bytes);
    const size_t bucket = fpga_p2_residency_bucket(key_hash);
    size_t       insertion_bucket = P2_WEIGHT_RESIDENCY_INDEX_BUCKETS;
    for (size_t probe = 0; probe < P2_WEIGHT_RESIDENCY_INDEX_MAX_PROBES; ++probe) {
        const size_t index_bucket = (bucket + probe) & (P2_WEIGHT_RESIDENCY_INDEX_BUCKETS - 1U);
        if (g_p2_residency_index[index_bucket] == P2_WEIGHT_RESIDENCY_NO_SLOT) {
            insertion_bucket = index_bucket;
            break;
        }
    }
    if (insertion_bucket == P2_WEIGHT_RESIDENCY_INDEX_BUCKETS) {
        g_p2_residency_probe_exhausted++;
        return true;
    }

    const long long build0 = now_us();
    if (!fpga_p2_residency_pack_ram(src0, row0, rows, k_block0, group_blocks, group_beats)) {
        fpga_fatal("P2 residency pack failed row0=%lld rows=%d k_block0=%lld group_blocks=%d", (long long) row0, rows,
                   (long long) k_block0, group_blocks);
    }
    memset(g_p2_residency_build_scale + scale_bytes, 0, param_bytes - scale_bytes);

    // Reserve before touching DDR; a failed range is never reused in this process.
    const uint32_t slot     = (uint32_t) g_p2_residency_next_slot++;
    g_p2_residency_next_off = allocation_end;
    fpga_p2_residency_mark_blocks(allocation_end);
    volatile uint8_t * const ddr_weight = ddr_ptr(qs_off, qs_bytes);
    volatile uint8_t * const ddr_scale  = ddr_ptr(scale_off, param_bytes);
    fpga_p2_residency_store(ddr_weight, g_p2_residency_build_weight, qs_bytes);
    fpga_p2_residency_store(ddr_scale, g_p2_residency_build_scale, param_bytes);
    uint8_t    actual  = 0U;
    const bool sync_ok = fpga_p2_ddr_sync(qs_off, qs_bytes, false, "p2_residency_qs") &&
                         fpga_p2_ddr_sync(scale_off, param_bytes, false, "p2_residency_scales");
    const size_t qs_bad    = !sync_ok ? 0U :
        fpga_p2_residency_mismatch(ddr_weight, g_p2_residency_build_weight, qs_bytes, &actual);
    const size_t scale_bad = qs_bad != qs_bytes ? 0U :
        fpga_p2_residency_mismatch(ddr_scale, g_p2_residency_build_scale, param_bytes, &actual);
    if (qs_bad != qs_bytes || scale_bad != param_bytes) {
        g_p2_residency_build_failures++;
        g_p2_residency_miss_verify++;
        g_p2_residency_build_us += now_us() - build0;
        LOGE("P2 residency readback failed slot=%u sync_ok=%d qs_off=0x%08x qs_bad=%zu/%zu scale_bad=%zu/%zu "
             "actual=0x%02x action=stop_building",
             slot, sync_ok ? 1 : 0, qs_off, qs_bad, qs_bytes, scale_bad, param_bytes, actual);
        return false;
    }

    fpga_p2_resident_tile_t tile = {};
    tile.enabled          = true;
    tile.sealed           = true;
    tile.tensor           = src0;
    tile.data             = src0->data;
    tile.type             = src0->type;
    tile.layout_version   = P2_WEIGHT_RESIDENCY_LAYOUT_V2;
    tile.row0             = row0;
    tile.rows             = rows;
    tile.k_block0         = k_block0;
    tile.group_blocks     = group_blocks;
    tile.group_beats      = group_beats;
    tile.qs_bytes         = qs_bytes;
    tile.scale_bytes      = scale_bytes;
    tile.allocation_bytes = qs_padded + scale_padded;
    tile.qs_off           = qs_off;
    tile.scale_off        = scale_off;
    tile.epoch            = g_p2_weight_residency_epoch;
    tile.stream_protocol  = g_stream_protocol_version;
    tile.bitstream_id     = g_bitstream_id;
    tile.p2_abi           = g_p2_stream_abi_signature;
    tile.key_hash         = key_hash;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        tile.ne[d] = src0->ne[d];
        tile.nb[d] = src0->nb[d];
    }
    tile.scale_count              = scale_bytes / sizeof(uint16_t);
    tile.seal                     = ((uint32_t) key_hash ^ (uint32_t) (key_hash >> 32U) ^ qs_off) | 1U;
    tile.metadata_validated_epoch = tile.epoch;
    tile.metadata_seal =
        fpga_p2_residency_metadata_seal(tile.seal, tile.scale_count, tile.metadata_validated_epoch);
    g_p2_resident_tiles[slot]              = tile;
    g_p2_residency_index[insertion_bucket] = slot;
    g_p2_resident_tile_count++;
    g_p2_residency_builds++;
    g_p2_residency_build_us += now_us() - build0;
    g_p2_residency_logical_bytes += (long long) (qs_bytes + scale_bytes);
    return true;
}

// Called at the start of a matmul, while no tile or helper task is in flight. Each tensor is
// offered once; tiles that do not fit the budget keep the direct staging path.
static void fpga_p2_residency_build_tensor(const struct ggml_tensor * src0, int64_t n, int64_t nb) {
    if (!g_p2_weight_residency_enabled || g_p2_residency_build_stopped || !g_p2_pack_dma_pipeline_enabled ||
        std::find(g_p2_residency_scanned.begin(), g_p2_residency_scanned.end(), src0) !=
            g_p2_residency_scanned.end()) {
        return;
    }
    if (!fpga_p2_residency_hw_idle()) {
        g_p2_residency_miss_quiescence++;
        return;  // offered again at the next matmul of this tensor
    }
    g_p2_residency_scanned.push_back(src0);
    for (int64_t row0 = 0; row0 < n; row0 += g_vpu_max_rows) {
        const int rows = (int) std::min<int64_t>(g_vpu_max_rows, n - row0);
        for (int64_t k_block0 = 0; k_block0 < nb;) {
            const int group_blocks = packed_q8_group_blocks_for_rows(rows, (int) (nb - k_block0));
            if (!fpga_p2_residency_build_tile(src0, row0, rows, k_block0, group_blocks)) {
                g_p2_residency_build_stopped = true;
                return;
            }
            k_block0 += group_blocks;
        }
    }
}

static bool fpga_p2_residency_job_still_valid(const fpga_tile_job_t & job) {
    if (!job.p2_residency_hit) {
        return true;
    }
    const bool valid = g_p2_weight_residency_enabled && job.p2_residency_slot < g_p2_resident_tiles.size() &&
                       job.weight_src_off == g_p2_resident_tiles[job.p2_residency_slot].qs_off &&
                       job.weight_bytes == g_p2_resident_tiles[job.p2_residency_slot].qs_bytes &&
                       (!job.p3_split_scale ||
                        job.scale_src_off == g_p2_resident_tiles[job.p2_residency_slot].scale_off) &&
                       job.p2_residency_epoch == g_p2_resident_tiles[job.p2_residency_slot].epoch &&
                       job.p2_residency_seal == g_p2_resident_tiles[job.p2_residency_slot].seal &&
                       fpga_p2_residency_host_metadata_valid_timed(g_p2_resident_tiles[job.p2_residency_slot]) &&
                       fpga_p2_residency_identity_matches(g_p2_resident_tiles[job.p2_residency_slot], job.src0, job.row0,
                                                          job.rows, job.k_block0, job.group_blocks, job.group_beats,
                                                          job.weight_bytes,
                                                          (size_t) job.rows * (size_t) job.group_blocks * sizeof(uint16_t));
    if (!valid) {
        fpga_p2_residency_log(
            "INVALIDATE", "reason=post_selection_binding_mismatch job=%u tile=%u slot=%u weight_src_off=0x%08x "
                          "weight_bytes=%zu action=no_dma_no_start",
            job.job_id, job.tile_id, job.p2_residency_slot, job.weight_src_off, job.weight_bytes);
        fpga_p2_residency_poison_slot(job.p2_residency_slot, "post_selection_binding_mismatch");
    }
    return valid;
}

static void fpga_p2_residency_log(const char * event, const char * fmt, ...) {
    FILE * fp = fpga_log_fp();
    fprintf(fp, "[P2_RESIDENCY] event=%s ", event ? event : "?");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(fp, fmt, ap);
    va_end(ap);
    fprintf(fp, "\n");
    fpga_log_finish_line(fp, true);
}

// ===== 10. Submit, drain, result read =====

static int64_t ddr_read_spu_q16_row(uint32_t off, uint16_t * row_id) {
    if ((off & 0x3U) != 0) {
        fpga_fatal("DDR SPU row read requires 32-bit alignment off=0x%08x", off);
    }
    const volatile uint32_t * src = (volatile const uint32_t *) ddr_ptr(off, 16U);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    // Normal SPU rows are 16-byte aligned. Keep the scalar reader for callers
    // that satisfy only the existing 32-bit alignment contract.
    if ((reinterpret_cast<uintptr_t>(src) & 7U) == 0U) {
        const volatile uint64_t * wide = reinterpret_cast<const volatile uint64_t *>(src);
        const uint64_t low = wide[0];
        const uint64_t high = wide[1];
        if (row_id) {
            *row_id = static_cast<uint16_t>(low & 0xffffU);
        }
        // Bits 15:0 hold the row ID; bits 79:16 hold the signed accumulator.
        // Unsigned shifts discard padding bits 127:80 without sign extension.
        const uint64_t accum_bits = (low >> 16U) | (high << 48U);
        int64_t accum;
        memcpy(&accum, &accum_bits, sizeof(accum));
        return accum;
    }
#endif
    const uint32_t word0 = src[0];
    const uint32_t word1 = src[1];
    const uint32_t word2 = src[2];
    if (row_id) {
        *row_id = (uint16_t) (word0 & 0xffffU);
    }
    uint64_t accum_u = ((uint64_t) (word0 >> 16)) | ((uint64_t) word1 << 16) | ((uint64_t) (word2 & 0xffffU) << 48);
    return (int64_t) accum_u;
}

// IP compute timing. A dedicated polling thread cost 1.8% decode speed, so the main thread
// times a few jobs per tile geometry instead: START to the last SPU_OUT row written. The IP
// works from its own BRAM, so jobs that are not sampled reuse the time of their geometry.
static constexpr long long IP_TIMER_FIRST_SAMPLES = 8;
static constexpr long long IP_TIMER_SAMPLE_EVERY  = 512;
static constexpr long long IP_TIMER_MAX_WAIT_NS   = 10000000LL;

struct fpga_ip_timer_entry_t {
    int       rows, group_blocks;
    bool      p3;
    long long jobs, samples;
    long long min_ns, max_ns, sum_ns;
};
static std::array<fpga_ip_timer_entry_t, 64> g_ip_timer       = {};
static size_t                                g_ip_timer_count = 0;
static bool                                  g_ip_timer_valid = true;
static long long                             g_ip_timer_carry_ns = 0;  // sub-microsecond remainder

static long long monotonic_now_ns(void) {
    struct timespec ts = {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) ts.tv_sec * 1000000000LL + (long long) ts.tv_nsec;
}

static void fpga_ip_timer_reset(void) {
    g_ip_timer          = {};
    g_ip_timer_count    = 0;
    g_ip_timer_valid    = true;
    g_ip_timer_carry_ns = 0;
}

static fpga_ip_timer_entry_t * fpga_ip_timer_entry(const fpga_tile_job_t & job) {
    for (size_t i = 0; i < g_ip_timer_count; ++i) {
        fpga_ip_timer_entry_t & e = g_ip_timer[i];
        if (e.rows == job.rows && e.group_blocks == job.group_blocks && e.p3 == job.p3_split_scale) {
            return &e;
        }
    }
    if (g_ip_timer_count == g_ip_timer.size()) {
        return nullptr;
    }
    fpga_ip_timer_entry_t & e = g_ip_timer[g_ip_timer_count++];
    e.rows         = job.rows;
    e.group_blocks = job.group_blocks;
    e.p3           = job.p3_split_scale;
    return &e;
}

// Call right after START. Read-only: the drain path still owns every completion and error check,
// so a failed sample only marks the timing as unavailable.
static void fpga_ip_timer_observe(fpga_tile_job_t & job, long long start_ns) {
    job.ip_compute_us = 0;
    if (!g_ip_timer_valid) {
        return;
    }
    fpga_ip_timer_entry_t * e = fpga_ip_timer_entry(job);
    if (!e) {
        g_ip_timer_valid = false;
        LOGE("IP timer table full; IP compute time is reported as unavailable");
        return;
    }
    if (e->jobs < IP_TIMER_FIRST_SAMPLES || e->jobs % IP_TIMER_SAMPLE_EVERY == 0) {
        long long elapsed = 0;
        bool      done    = false;
        while (!done && elapsed <= IP_TIMER_MAX_WAIT_NS) {
            done    = vpu_rd32(REG_SPU_STREAM_OUT) - job.spu_stream_out_before >= (uint32_t) job.rows;
            elapsed = monotonic_now_ns() - start_ns;
        }
        if (!done) {
            g_ip_timer_valid = false;
            LOGE("IP timer sample timed out job=%u; IP compute time is reported as unavailable", job.job_id);
            return;
        }
        // The minimum rejects samples stretched by preemption of this thread.
        e->min_ns = e->samples == 0 ? elapsed : std::min(e->min_ns, elapsed);
        e->max_ns = std::max(e->max_ns, elapsed);
        e->sum_ns += elapsed;
        ++e->samples;
    }
    ++e->jobs;
    g_ip_timer_carry_ns += e->min_ns;
    job.ip_compute_us = g_ip_timer_carry_ns / 1000;
    g_ip_timer_carry_ns %= 1000;
}

static void fpga_ip_timer_log(void) {
    for (size_t i = 0; i < g_ip_timer_count; ++i) {
        const fpga_ip_timer_entry_t & e = g_ip_timer[i];
        if (e.samples == 0) {
            continue;
        }
        const double macs = (double) e.rows * e.group_blocks * VPU_QK8_0;
        fpga_log_line(true, "IP_COMPUTE", true,
                      "valid=%d rows=%d blocks=%d p3=%d jobs=%lld samples=%lld min_us=%.3f avg_us=%.3f max_us=%.3f "
                      "gmac_per_s=%.2f",
                      g_ip_timer_valid ? 1 : 0, e.rows, e.group_blocks, e.p3 ? 1 : 0, e.jobs, e.samples,
                      e.min_ns / 1000.0, (double) e.sum_ns / (double) e.samples / 1000.0, e.max_ns / 1000.0,
                      macs / (double) e.min_ns);
    }
}

static bool fpga_submit_q8_tile_job(fpga_tile_job_t & job, fpga_stage_totals_t * totals) {
    if (!fpga_p2_residency_job_still_valid(job)) {
        LOGE("P2_RESIDENCY_POST_SELECTION_FAIL job=%u tile=%u action=no_start_no_cpu_fallback", job.job_id,
             job.tile_id);
        return false;
    }
    if (job.weight_prefetched && job.weight_bank_reused) {
        LOGE("P2 WEIGHT prefetch state invalid job=%u tile=%u", job.job_id, job.tile_id);
        return false;
    }
    if (job.scale_prefetched && (!job.weight_prefetched || !job.p3_split_scale)) {
        LOGE("P2 SCALE prefetch state invalid job=%u tile=%u weight_prefetched=%d p3=%d", job.job_id, job.tile_id,
             job.weight_prefetched ? 1 : 0, job.p3_split_scale ? 1 : 0);
        return false;
    }
    const bool weight_dma_needed = !job.weight_bank_reused && !job.weight_prefetched;
    vpu_select_banks(job.bank, job.bank);
    vpu_wr32(REG_CTRL, CTRL_CLEAR_DONE);
    const uint32_t launch_mode =
        VPU_MODE_PACKED_Q8 | (g_spu_q8_scale_stream_supported ? VPU_MODE_P2_TWO_ROW : 0U) |
        (job.act_held ? VPU_MODE_ACT_HELD : 0U);
    configure_vpu(job.rows, job.group_beats, launch_mode);
    vpu_write_tile_descriptor(job, FPGA_SLOT_DMA_FILLING, FPGA_SLOT_FREE, 0x00000101U);
    if (g_p2_init_requested && !fpga_commit_p2_dma_filling_descriptor(job)) {
        return false;
    }

    const long long dma_act0       = now_us();
    vpu_select_banks(job.bank, job.bank);
    if (!job.act_bank_reused && !fpga_dma_write_to_ip(ACT_BASE, job.act_bytes, "ACT")) {
        return false;
    }
    const long long dma_act1 = now_us();

    const long long dma_weight0       = now_us();
    vpu_select_banks(job.bank, job.bank);
    if (weight_dma_needed && g_dual_weight_enabled) {
        if (!fpga_dual_weight_transfer(job, nullptr, 0U, "WEIGHT", nullptr)) {
            return false;
        }
    } else if (weight_dma_needed &&
        !fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) job.weight_src_off, LMM_BASE_PHYS + (uint64_t) WEIGHT_BASE,
                       job.weight_bytes, "WEIGHT")) {
        return false;
    }
    const long long dma_weight1 = now_us();

    const long long dma_scale0 = now_us();
    // A completed prior tile must release SPU ownership before this shared
    // parameter window can be overwritten.
    if (g_spu_q8_scale_stream_supported && !wait_spu_stream_quiescent("before SPU_PARAM DMA", false)) {
        return false;
    }
    long long scratch_stage_us = 0;
    long long scratch_dma_us = 0;
    if (job.p3_split_scale) {
        const long long scratch_stage_start = now_us();
        const int b = job.bank & 1;
        if (!job.p3_scratch_valid || !job.p3_act_group || job.group_blocks <= 0 || job.group_blocks > 64 ||
            job.scratch_bytes != fpga_p3_scratch_bytes(job.group_blocks) || job.scale_bytes > P3_BANK_BYTES) {
            LOGE("P3 submit invalid scale/scratch geometry job=%u tile=%u bank=%d", job.job_id, job.tile_id, b);
            return false;
        }
        if (!(job.act_bank_reused && job.p3_scratch_valid[b])) {
            const long long scratch_mmio_start = now_us();
            uint32_t words[32];
            const size_t n = job.scratch_bytes / sizeof(uint32_t);
            if (n == 0U || n > 32U ||
                !fpga_p3_pack_scratch_words(job.p3_act_group, job.group_blocks, words, n)) {
                LOGE("P3 SCRATCH MMIO packing failed job=%u tile=%u bank=%d words=%zu",
                     job.job_id, job.tile_id, b, n);
                return false;
            }
            const uint32_t base = SPU_SCRATCH_BASE + (uint32_t) b * P3_BANK_BYTES;
            for (size_t j = 0; j < n; ++j) vpu_wr32(base + (uint32_t) j * 4U, words[j]);
            mmio_fence();
            const uint32_t got = vpu_rd32(base + (uint32_t) (n - 1U) * 4U);
            if (got != words[n - 1U]) {
                LOGE("P3 SCRATCH MMIO readback mismatch job=%u tile=%u bank=%d word=%zu got=0x%08x want=0x%08x",
                     job.job_id, job.tile_id, b, n - 1U, got, words[n - 1U]);
                return false;
            }
            job.p3_scratch_valid[b] = true;
            // Historical scratch_dma_us includes the entire MMIO block in this mode.
            scratch_dma_us = now_us() - scratch_mmio_start;
            if (totals) {
                totals->scratch_dma_us += scratch_dma_us;
                totals->scratch_bytes += (long long) job.scratch_bytes;
                ++totals->scratch_mmio_jobs;
            }
        }
        scratch_stage_us = now_us() - scratch_stage_start;
    }
    if (!job.scale_prefetched) {
        if (job.p3_split_scale) {
            const uint32_t param_off = SPU_PARAM_BASE + (uint32_t) (job.bank & 1) * P3_BANK_BYTES;
            if (!fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) job.scale_src_off, LMM_BASE_PHYS + param_off,
                               job.scale_bytes, "SPU_SCALE")) return false;
        } else if (!fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) job.scale_src_off,
                                  LMM_BASE_PHYS + (uint64_t) SPU_PARAM_BASE, job.scale_bytes, "SPU_SCALE")) {
            return false;
        }
    }
    const long long dma_scale1 = now_us();

    job.dma_act_us              = job.act_bank_reused ? 0 : dma_act1 - dma_act0;
    job.dma_weight_us           = weight_dma_needed ? dma_weight1 - dma_weight0 : 0;
    job.dma_scale_us            = dma_scale1 - dma_scale0 - scratch_stage_us;
    job.spu_stream_count_before = vpu_rd32(REG_SPU_STREAM_COUNT);
    job.spu_stream_done_before  = vpu_rd32(REG_SPU_STREAM_DONE);
    job.spu_stream_out_before   = vpu_rd32(REG_SPU_STREAM_OUT);
    job.spu_stream_drop_before  = vpu_rd32(REG_SPU_STREAM_DROP);
    job.spu_stream_error_before = vpu_rd32(REG_SPU_STREAM_ERROR);
    const int bank_index = job.bank & 1;
    const long long h2ip_us = job.dma_act_us + job.dma_weight_us + job.dma_scale_us + scratch_dma_us;
    if (totals) {
        totals->dma_act_us += job.dma_act_us;
        totals->dma_weight_us += job.dma_weight_us;
        totals->dma_scale_us += job.dma_scale_us;
        totals->bank_h2ip_us[bank_index] += h2ip_us;
        totals->bank_jobs[bank_index]++;
        totals->activation_bytes += job.act_bank_reused ? 0 : job.act_bytes;
        totals->weight_bytes += weight_dma_needed ? job.weight_bytes : 0;
        totals->scale_bytes += job.scale_bytes;
        totals->result_bytes += job.spu_result_bytes;
        totals->vpu_runs++;
    }

    vpu_write_tile_descriptor(job, FPGA_SLOT_COMPUTING, FPGA_SLOT_FREE, 0x00000101U);
    mmio_fence();
    const long long ip_start_ns = monotonic_now_ns();
    vpu_wr32(REG_CTRL, CTRL_START);
    mmio_fence();
    job.event_launch_us = monotonic_now_us();
    fpga_ip_timer_observe(job, ip_start_ns);
    if (totals && job.handoff_prev_output_ready_us > 0 && job.event_launch_us >= job.handoff_prev_output_ready_us) {
        totals->scheduler_output_to_launch_us += job.event_launch_us - job.handoff_prev_output_ready_us;
        totals->scheduler_handoffs++;
    }
    if (totals && job.handoff_prev_retire_us > 0 && job.event_launch_us >= job.handoff_prev_retire_us) {
        totals->scheduler_retire_to_launch_us += job.event_launch_us - job.handoff_prev_retire_us;
    }
    if (totals && job.event_launch_us > 0 &&
        (totals->first_ip_launch_mono_us == 0 || job.event_launch_us < totals->first_ip_launch_mono_us)) {
        totals->first_ip_launch_mono_us = job.event_launch_us;
    }

    if (job.weight_prefetched) ++g_p2_weight_prefetch_consumed;
    if (job.scale_prefetched) ++g_zdma_chain_scale_consumed;
    return true;
}

static bool fpga_wait_and_drain_q8_tile_job(fpga_tile_job_t &     job,
                                            fpga_stage_totals_t * totals,
                                            const char *          tensor_name,
                                            int                   layer_id,
                                            int64_t               k,
                                            int64_t               n,
                                            int64_t               m,
                                            int                   attempt) {
    const long long drain_start = now_us();
    if (job.output_dma_ready || job.hardware_released || job.result_consumed) {
        LOGE("P2 result ownership violation before drain job=%u", job.job_id);
        return false;
    }
    uint32_t vpu_status = 0;
    if (!wait_vpu_done(&vpu_status)) {
        LOGE(
            "VPU failed tensor=%s layer=%d shape=K%lld_N%lld_M%lld tile=%u job=%u bank=%d attempt=%d status=0x%08x "
            "progress=0x%08x",
            tensor_name ? tensor_name : "?", layer_id, (long long) k, (long long) n, (long long) m, job.tile_id,
            job.job_id, job.bank, attempt, vpu_status, vpu_rd32(REG_PROGRESS));
        return false;
    }
    if (!vpu_verify_done_job(job, vpu_status)) {
        return false;
    }
    if (!wait_spu_stream_outputs(job)) {
        g_pl_scale_stream_drops += (long long) (vpu_rd32(REG_SPU_STREAM_DROP) - job.spu_stream_drop_before);
        g_pl_scale_stream_errors += (long long) (vpu_rd32(REG_SPU_STREAM_ERROR) - job.spu_stream_error_before);
        return false;
    }
    const long long drain_wait_us = now_us() - drain_start;
    if (totals) {
        totals->drain_wait_us += drain_wait_us;
        if (drain_wait_us > 5) ++totals->drain_wait_jobs;
    }
    // drain_wait excludes the following P3 lock-release polling interval.
    if (job.p3_split_scale) {
        const long long lock_start = now_us();
        while (true) {
            const uint32_t status = vpu_rd32(REG_P3_STREAM_STATUS);
            if ((status & P3_STATUS_SPLIT_ENABLE) == 0U || now_us() - lock_start > P3_LOCK_WAIT_TIMEOUT_US) {
                LOGE("P3 drain lock/mode failure job=%u tile=%u bank=%d status=0x%08x",
                     job.job_id, job.tile_id, job.bank, status);
                return false;
            }
            if ((status & P3_STATUS_LOCK_VALID) == 0U) break;
        }
        if (totals) ++totals->p3_jobs;
    }
    job.event_spu_finality_us = monotonic_now_us();
    if (totals && job.event_spu_finality_us > totals->last_ip_output_ready_mono_us) {
        totals->last_ip_output_ready_mono_us = job.event_spu_finality_us;
    }

    if (!fpga_write_post_spu_descriptor(job, FPGA_SLOT_FREE, FPGA_SLOT_DMA_DRAINING, 0x00000101U,
                                        "spu_out_dma_draining", false)) {
        return false;
    }
    vpu_select_banks(job.bank, job.bank);
    const long long dma_result0       = now_us();
    if (!fpga_dma_read_from_ip(SPU_OUT_BASE, job.spu_result_bytes, "SPU_OUT")) {
        return false;
    }
    const long long dma_result1 = now_us();
    job.dma_result_us           = dma_result1 - dma_result0;
    if (!fpga_write_post_spu_descriptor(job, FPGA_SLOT_FREE, FPGA_SLOT_HOST_CONSUMING, 0x00000101U,
                                        "spu_out_host_consuming", false)) {
        return false;
    }

    const int bank_index = job.bank & 1;
    if (totals) {
        totals->dma_result_us += job.dma_result_us;
        totals->ip_compute_us += job.ip_compute_us;
        totals->bank_compute_us[bank_index] += job.ip_compute_us;
        totals->bank_ip2host_us[bank_index] += job.dma_result_us;
    }

    job.output_dma_ready = true;
    return true;
}

static bool fpga_release_pl_scaled_q8_tile_job(fpga_tile_job_t & job, bool pending_host_read = false,
                                               int bank_regs = -1) {
    if (!job.output_dma_ready || job.hardware_released || (!job.result_consumed && !pending_host_read)) {
        LOGE("P2 result ownership violation before release job=%u", job.job_id);
        return false;
    }
    // A pending DDR read may outlive hardware ownership only after an exact
    // FREE/FREE readback. It must not issue any descriptor writes after B starts.
    if (!fpga_write_post_spu_descriptor(job, FPGA_SLOT_FREE, FPGA_SLOT_FREE, 0x00000000U,
                                       "final_free_free", true, pending_host_read, bank_regs)) {
        return false;
    }
    job.hardware_released = true;
    job.event_retire_us = monotonic_now_us();
    return true;
}

// Ownership, span and ldp-alignment checks before any SPU_OUT row is read.
static bool fpga_p2_result_read_check(const fpga_tile_job_t & job,
                                      const std::vector<float> & accum,
                                      bool release_after_read) {
    if (!job.output_dma_ready || job.result_consumed || job.hardware_released == release_after_read) {
        LOGE("P2 result ownership violation before consume job=%u", job.job_id);
        return false;
    }
    if (job.rows <= 0 || (size_t) job.rows > (SPU_OUT_END - SPU_OUT_BASE) / 16U ||
        (size_t) job.rows * 16U > job.spu_result_bytes || job.col < 0 ||
        (job.dst_rows ? job.col != 0 :
                        (size_t) job.rows > accum.size() ||
                            (uint64_t) job.col > (accum.size() - (size_t) job.rows) / (size_t) job.rows) ||
        (size_t) job.result_ddr_off + (size_t) job.rows * 16U > SPU_OUT_END - SPU_OUT_BASE) {
        LOGE("P2 result span rejected job=%u", job.job_id);
        return false;
    }
#if defined(__aarch64__)
    const uint32_t out_off = SPU_OUT_BASE + job.result_ddr_off;
    if ((reinterpret_cast<uintptr_t>(ddr_ptr(out_off, (size_t) job.rows * 16U)) & 15U) != 0U) {
        LOGE("P2 result ldp requires 16-byte SPU_OUT alignment job=%u", job.job_id);
        return false;
    }
#endif
    return true;
}

// Unpacks one 16-byte SPU_OUT row: row id in bits [15:0], signed Q16 value in bits [79:16].
static inline int64_t fpga_p2_result_decode_row(uint64_t low, uint64_t high, uint16_t * row_id) {
    *row_id = (uint16_t) low;
    const uint64_t bits = (low >> 16U) | (high << 48U);
    int64_t q16;
    memcpy(&q16, &bits, sizeof(q16));
    return q16;
}

static inline bool fpga_p2_result_accumulate_row(const fpga_tile_job_t & job, float * out, bool add, int row,
                                                 uint16_t row_id, int64_t q16) {
    if (row_id != (uint16_t) row) {
        LOGE("SPU_OUT row mismatch job=%u tile=%u bank=%d row=%d got_row=%u q16=%lld", job.job_id, job.tile_id,
             job.bank, row, (unsigned) row_id, (long long) q16);
        return false;
    }
    const float value = (float) q16 * (1.0f / 65536.0f);
    out[(size_t) row] = add ? out[(size_t) row] + value : value;
    return true;
}

// Reads rows [row_begin, row_end) of SPU_OUT and accumulates them into accum.
// Rows are always consumed in ascending order, each exactly once per job.
static bool fpga_p2_result_read_rows(fpga_tile_job_t & job, std::vector<float> & accum, int row_begin, int row_end) {
    float * const out = job.dst_rows ? job.dst_rows : &accum[(size_t) (job.col * job.rows)];
    const bool    add = !job.dst_rows || job.k_block0 != 0;  // a row range's first column group replaces dst
    const volatile uint32_t * result_src = reinterpret_cast<const volatile uint32_t *>(
        ddr_ptr(SPU_OUT_BASE + job.result_ddr_off, (size_t) job.rows * 16U));
    int row = row_begin;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const bool wide_result = (reinterpret_cast<uintptr_t>(result_src) & 7U) == 0U;
    const volatile uint64_t * wide_src = reinterpret_cast<const volatile uint64_t *>(result_src);
#if defined(__aarch64__)
    // Two rows per Device access; fpga_p2_result_read_check and fpga_init guarantee 16-byte alignment.
    if (wide_result && k_fpga_pair_mem_ops) {
        for (; row + 2 <= row_end; row += 2) {
            alignas(16) uint64_t buf[4];
            __asm__ __volatile__("ldp q16, q17, [%1]\n\t"
                                 "stp q16, q17, [%0]"
                                 : : "r"(buf), "r"(wide_src + (size_t) row * 2U) : "v16", "v17", "memory");
            uint16_t row_id;
            int64_t  q16 = fpga_p2_result_decode_row(buf[0], buf[1], &row_id);
            if (!fpga_p2_result_accumulate_row(job, out, add, row, row_id, q16)) return false;
            q16 = fpga_p2_result_decode_row(buf[2], buf[3], &row_id);
            if (!fpga_p2_result_accumulate_row(job, out, add, row + 1, row_id, q16)) return false;
        }
    }
#endif
#else
    (void) result_src;
#endif
    for (; row < row_end; ++row) {
        uint16_t row_id = 0xffffU;
        int64_t q16;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if (wide_result) {
            const volatile uint64_t * wide = wide_src + (size_t) row * 2U;
            uint64_t low, high;
#if defined(__aarch64__)
            __asm__ __volatile__("ldp %0, %1, [%2]" : "=&r"(low), "=&r"(high) : "r"(wide) : "memory");
#else
            low = wide[0];
            high = wide[1];
#endif
            q16 = fpga_p2_result_decode_row(low, high, &row_id);
        } else
#endif
        {
            q16 = ddr_read_spu_q16_row(SPU_OUT_BASE + job.result_ddr_off + (uint32_t) row * 16U, &row_id);
        }
        if (!fpga_p2_result_accumulate_row(job, out, add, row, row_id, q16)) return false;
    }
    return true;
}

// Accounting and optional release after every row was read.
static bool fpga_p2_result_read_publish(fpga_tile_job_t &      job,
                                        fpga_stage_totals_t *  totals,
                                        long long              host_read_us,
                                        bool                   release_after_read) {
    job.host_result_us = host_read_us;
    job.result_consumed = true;
    const int bank_index = job.bank & 1;
    if (totals) {
        totals->host_result_us += host_read_us;
        totals->bank_host_read_us[bank_index] += host_read_us;
    }
    if (release_after_read && !fpga_release_pl_scaled_q8_tile_job(job)) {
        return false;
    }
    return true;
}

static bool fpga_accumulate_pl_scaled_q8_tile_job(fpga_tile_job_t & job,
                                                  std::vector<float> &    accum,
                                                  fpga_stage_totals_t *   totals,
                                                  bool release_after_read = true) {
    if (!fpga_p2_result_read_check(job, accum, release_after_read)) return false;
    const long long result0 = now_us();
    if (!fpga_p2_result_read_rows(job, accum, 0, job.rows)) return false;
    return fpga_p2_result_read_publish(job, totals, now_us() - result0, release_after_read);
}

static bool fpga_p2_prefetch_host_step(fpga_p2_prefetch_read_ctx_t & ctx) {
    return ctx.host_work(ctx.host_context, ctx.host_step++);
}

// One bounded piece of host work per DMA poll.
static bool fpga_p2_prefetch_read_poll_chunked(void * context, long long elapsed_us) {
    (void) elapsed_us;
    auto * const ctx = static_cast<fpga_p2_prefetch_read_ctx_t *>(context);
    if (!ctx) return false;
    if (ctx->host_work && ctx->host_step == P2HW_ADMIT) return fpga_p2_prefetch_host_step(*ctx);
    if (!ctx->job || ctx->done) {
        if (!ctx->ok) return false;
        return !ctx->host_work || ctx->host_step >= P2HW_COUNT || fpga_p2_prefetch_host_step(*ctx);
    }
    if (!ctx->accum) return false;
    if (!ctx->started) {
        ctx->started  = true;
        ctx->next_row = 0;
        ctx->read_us  = 0;
        if (!fpga_p2_result_read_check(*ctx->job, *ctx->accum, false)) { ctx->done = true; ctx->ok = false; return false; }
    }
    const int end = std::min(ctx->job->rows, ctx->next_row + P2_HOOK_READ_ROWS);
    const long long t0 = now_us();
    const bool rows_ok = fpga_p2_result_read_rows(*ctx->job, *ctx->accum, ctx->next_row, end);
    ctx->read_us += now_us() - t0;
    if (!rows_ok) { ctx->done = true; ctx->ok = false; return false; }
    ctx->next_row = end;
    if (end < ctx->job->rows) return true;
    ctx->done = true;
    ctx->ok = fpga_p2_result_read_publish(*ctx->job, ctx->totals, ctx->read_us, false);
    if (ctx->ok) ++g_p2_weight_prefetch_hook_reads;
    return ctx->ok;
}

// Only called when started && !done: reads the remaining rows in one go, then publishes.
static bool fpga_p2_prefetch_read_finish(fpga_p2_prefetch_read_ctx_t & ctx) {
    if (!ctx.started || ctx.done || !ctx.job || !ctx.accum) {
        LOGE("P2 chunked result read finish precondition failed");
        return false;
    }
    const long long t0 = now_us();
    const bool rows_ok = fpga_p2_result_read_rows(*ctx.job, *ctx.accum, ctx.next_row, ctx.job->rows);
    ctx.read_us += now_us() - t0;
    ctx.done = true;
    ctx.ok = rows_ok && fpga_p2_result_read_publish(*ctx.job, ctx.totals, ctx.read_us, false);
    return ctx.ok;
}

// Completes the read that the load's hook left undone.
static bool fpga_p2_prefetch_read_complete(fpga_p2_prefetch_read_ctx_t & ctx) {
    if (!ctx.job || ctx.done) {
        return ctx.ok;
    }
    if (ctx.started) {
        ++g_p2_weight_prefetch_partial_reads;
        return fpga_p2_prefetch_read_finish(ctx);
    }
    ++g_p2_weight_prefetch_late_reads;
    return fpga_accumulate_pl_scaled_q8_tile_job(*ctx.job, *ctx.accum, ctx.totals, false);
}

static bool fpga_p2_weight_prefetch_promote(fpga_p2_dma_pipeline_lookahead_t & lookahead,
                                            fpga_p2_dma_pipeline_lookahead_t & ready) {
    if (!lookahead.valid || lookahead.consumed || (ready.valid && !ready.consumed)) return false;
    if (!fpga_p2_dma_pipeline_finalize(lookahead)) return false;
    ready = lookahead;
    ready.job.weight_prefetched = false;
    ready.job.scale_prefetched  = false;
    lookahead = {};
    return true;
}

static bool fpga_p2_weight_prefetch_dma(fpga_p2_dma_pipeline_lookahead_t & ready, const fpga_tile_job_t & running,
                                        fpga_p2_prefetch_read_ctx_t * read_ctx) {
    fpga_tile_job_t & job = ready.job;
    const int run_bank = running.bank & 1;
    if (!ready.valid || ready.consumed || ready.worker_submitted || ready.worker1_submitted ||
        ready.worker2_submitted || job.weight_prefetched || job.scale_prefetched || job.weight_bank_reused ||
        (job.bank & 1) == run_bank || job.weight_bytes == 0U ||
        !(job.p2_residency_hit ?
              fpga_p2_residency_job_still_valid(job) :
              fpga_p2_dma_pipeline_slot_ranges(job.weight_src_off, job.scale_src_off, job.weight_bytes,
                                               job.scale_bytes))) {
        LOGE("P2 WEIGHT prefetch precondition failed job=%u tile=%u", job.job_id, job.tile_id);
        return false;
    }
    fpga_dma_seg_t segs[ZDMA_CHAIN_MAX];
    size_t         seg_count  = 0U;
    uint64_t       seg_bytes  = 0U;
    bool           with_scale = false;
    if (g_zdma_chain_enabled) {
        // The running job locks only its own PARAM bank, so the idle bank can take SCALE with the WEIGHT.
        with_scale = g_zdma_chain_scale && job.p3_split_scale && job.scale_bytes > 0U &&
                     job.scale_bytes <= P3_BANK_BYTES;
        // Dual port: fpga_dual_weight_transfer() adds the even WEIGHT half, so segs holds only SCALE.
        if (!g_dual_weight_enabled) {
            const size_t weight_segs =
                (job.weight_bytes + g_zdma_max_transfer_bytes - 1U) / g_zdma_max_transfer_bytes;
            if (weight_segs + (with_scale ? 1U : 0U) > ZDMA_CHAIN_MAX) {
                LOGE("P2 WEIGHT prefetch chain too long job=%u tile=%u weight_bytes=%zu scale=%d max=%zu",
                     job.job_id, job.tile_id, job.weight_bytes, with_scale ? 1 : 0, ZDMA_CHAIN_MAX);
                return false;
            }
            for (size_t off = 0U; off < job.weight_bytes; off += g_zdma_max_transfer_bytes) {
                segs[seg_count++] = { DDR_BASE_PHYS + (uint64_t) job.weight_src_off + off,
                                      LMM_BASE_PHYS + (uint64_t) WEIGHT_BASE + off,
                                      std::min(g_zdma_max_transfer_bytes, job.weight_bytes - off), 4U };
            }
        }
        if (with_scale) {
            segs[seg_count++] = { DDR_BASE_PHYS + (uint64_t) job.scale_src_off,
                                  LMM_BASE_PHYS + (uint64_t) SPU_PARAM_BASE +
                                      (uint64_t) (job.bank & 1) * P3_BANK_BYTES,
                                  job.scale_bytes, 2U };
        }
        size_t ch0_weight_bytes = job.weight_bytes;
        if (g_dual_weight_enabled) {
            size_t odd_bytes = 0U;
            fpga_dual_weight_split_bytes(job, &ch0_weight_bytes, &odd_bytes);
        }
        seg_bytes = (uint64_t) ch0_weight_bytes + (with_scale ? (uint64_t) job.scale_bytes : 0U);
    }
    const uint32_t want_pre  = (uint32_t) (job.bank & 1) | ((uint32_t) run_bank << 1);
    const uint32_t want_post = (uint32_t) run_bank | ((uint32_t) run_bank << 1);
    vpu_select_banks(job.bank, run_bank);
    const uint32_t rb_pre = vpu_rd32(REG_BANK);
    if ((rb_pre & 3U) != want_pre) {
        vpu_select_banks(run_bank, run_bank);
        LOGE("P2 WEIGHT prefetch REG_BANK readback mismatch phase=pre want=0x%x got=0x%08x job=%u",
             want_pre, rb_pre, job.job_id);
        return false;
    }
    const fpga_dma_poll_hook_t hook = { fpga_p2_prefetch_read_poll_chunked, read_ctx };
    const fpga_dma_poll_hook_t * const poll_hook =
        (read_ctx && (read_ctx->job || read_ctx->host_work)) ? &hook : nullptr;
    const long long t0 = now_us();
    const bool dma_ok = g_dual_weight_enabled ?
        fpga_dual_weight_transfer(job, segs, seg_count, "PREFETCH_W", poll_hook) :
        g_zdma_chain_enabled ?
        fpga_dma_chain(segs, seg_count, "PREFETCH_W", poll_hook) :
        fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) job.weight_src_off,
                      LMM_BASE_PHYS + (uint64_t) WEIGHT_BASE, job.weight_bytes, "PREFETCH_W", poll_hook);
    const long long dt = now_us() - t0;
    vpu_select_banks(run_bank, run_bank);
    const uint32_t rb_post = vpu_rd32(REG_BANK);
    if (!dma_ok) return false;
    if ((rb_post & 3U) != want_post) {
        LOGE("P2 WEIGHT prefetch REG_BANK readback mismatch phase=post want=0x%x got=0x%08x job=%u",
             want_post, rb_post, job.job_id);
        return false;
    }
    job.weight_prefetched = true;
    job.scale_prefetched  = with_scale;
    if (g_zdma_chain_enabled) {
        ++g_zdma_chain_jobs;
        // Dual port: the even WEIGHT half is one more channel-0 segment besides the extras in segs.
        g_zdma_chain_segments += (long long) seg_count + (g_dual_weight_enabled ? 1 : 0);
        g_zdma_chain_bytes += seg_bytes;
        if (with_scale) ++g_zdma_chain_scale_prefetched;
    }
    ++g_p2_weight_prefetch_jobs;
    g_p2_weight_prefetch_bytes += (uint64_t) job.weight_bytes;
    g_p2_weight_prefetch_dma_us += dt;
    return true;
}

// ===== Early load =====
// Tile Y is loaded while tile X computes. Inside that load the host also takes X's result out over
// ZDMA channel 2 and writes Y's registers, so only START is left when the load ends.

static constexpr uint32_t EARLY_ACT_SLOT_BYTES    = 0x4000U;
static constexpr uint32_t EARLY_ACT_DDR_BASE      = ACT_BASE + 0x4000U;  // bank b at + b * EARLY_ACT_SLOT_BYTES
static constexpr uint32_t EARLY_RESULT_SLOT_BYTES = 0x1000U;             // 256 rows * 16 B
static constexpr uint32_t EARLY_RESULT_OFF        = 0x1000U;             // from SPU_OUT_BASE, bank b at + b * slot
static_assert(EARLY_ACT_DDR_BASE + 2U * EARLY_ACT_SLOT_BYTES <= ACT_END, "early ACT slots leave the ACT window");
static_assert(SPU_OUT_BASE + EARLY_RESULT_OFF + 2U * EARLY_RESULT_SLOT_BYTES <= SPU_OUT_END,
              "early result slots leave the SPU_OUT window");

// ZDMA channel 2: only the PL -> DDR result copies of the early load, and their start-up check.
#define DMA2_BASE_PHYS 0x00000000fd520000LL
static volatile dma_ctrl * g_dma2               = nullptr;
static int                 g_dma2_fd            = -1;
static bool                g_early_load_enabled = false;
static bool                g_early_was_enabled  = false;  // for the end-of-run log, after the close

// The first tile of the next FPGA matmul, loaded while the last tile of the current one computes.
static const struct ggml_tensor * g_next_src0         = nullptr;  // set by fpga_hint_next_matmul()
static bool                       g_next_load_enabled = false;    // FPGA_NEXT_LOAD; needs the early load
static fpga_tile_job_t            g_next_load         = {};       // the tile the idle bank holds, src0 == nullptr = none

// Returns nullptr when channel 2 is mapped and idle, else the reason. Nothing is written here.
static const char * fpga_early_open_dma2(volatile dma_ctrl ** regs, int * fd) {
    std::string dev, name, uio;
    size_t      bytes  = 0;
    uint64_t    offset = 0;
    if (!find_uio_device_by_addr(DMA2_BASE_PHYS, "dma-controller", &dev, &bytes, &name) || bytes != DMA_MMAP_SIZE ||
        !uio_name_from_dev_path(dev, &uio) || !parse_uio_map_offset(uio, &offset) || offset != 0U) {
        return "dma2_uio_not_found";
    }
    *fd = open(dev.c_str(), O_RDWR | O_SYNC | O_CLOEXEC);
    if (*fd < 0) {
        return "dma2_open_failed";
    }
    if (flock(*fd, LOCK_EX | LOCK_NB) != 0) {
        return "dma2_locked_by_other_process";
    }
    void * map = mmap(nullptr, DMA_MMAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, *fd, 0);
    if (map == MAP_FAILED) {
        return "dma2_mmap_failed";
    }
    *regs = static_cast<volatile dma_ctrl *>(map);
    return ((*regs)->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U ? "dma2_already_enabled" : nullptr;
}

// One look at channel 2: 0 = not done, 1 = done with want_bytes moved, -1 = error or wrong byte count.
static int fpga_dma2_poll(uint32_t want_bytes) {
    const uint32_t ctrl2 = g_dma2->ZDMA_CH_CTRL2;
    const uint32_t isr   = g_dma2->ZDMA_CH_ISR;
    if ((isr & ZDMA_ISR_ERROR_MASK) != 0U) {
        LOGE("ZDMA ch2 error isr=0x%08x ctrl2=0x%08x", isr, ctrl2);
        return -1;
    }
    if ((isr & ZDMA_ISR_DMA_DONE) == 0U || (ctrl2 & ZDMA_CTRL2_EN) != 0U) {
        return 0;
    }
    mmio_fence();
    const uint32_t moved = g_dma2->ZDMA_CH_TOTAL_BYTE;
    if (moved != want_bytes) {
        LOGE("ZDMA ch2 byte count mismatch want=%u got=%u", want_bytes, moved);
        return -1;
    }
    return 1;
}

// Every error path after channel 2 started waits here before its DDR destination may be reused.
static void fpga_dma2_drain(const char * why) {
    const long long t0    = now_us();
    long long       polls = 0;
    while ((g_dma2->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
        if (now_us() - t0 > g_dma_timeout_us) {
            fpga_fatal("ZDMA channel 2 EN remained set after %s; refusing slot reuse", why);
        }
        if ((++polls & 0x3FF) == 0) {
            sched_yield();
        }
    }
    mmio_fence();
}

static void fpga_early_load_close(void) {
    if (g_dma2) {
        const long long d0 = now_us();
        while ((g_dma2->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
            if (now_us() - d0 > g_dma_timeout_us) {
                LOGE("ZDMA ch2 EN remained set during cleanup ctrl2=0x%08x", g_dma2->ZDMA_CH_CTRL2);
                break;
            }
            sched_yield();
        }
        munmap(const_cast<dma_ctrl *>(g_dma2), DMA_MMAP_SIZE);
        g_dma2 = nullptr;
    }
    if (g_dma2_fd >= 0) {
        close(g_dma2_fd);
        g_dma2_fd = -1;
    }
    g_early_load_enabled = false;
    g_next_load_enabled  = false;
    g_next_src0          = nullptr;
    g_next_load          = {};
}

// A known pattern goes to PL SPU_OUT on channel 0 and comes back on channel 2, over the path of the result
// copies. Returns "ok" or the failed check.
static const char * fpga_early_load_self_test(void) {
    static constexpr uint32_t BYTES        = EARLY_RESULT_SLOT_BYTES;
    static constexpr uint32_t READBACK_OFF = SPU_OUT_BASE + EARLY_RESULT_OFF;

    const size_t words = BYTES / sizeof(uint32_t);
    volatile uint32_t * const want = ddr_checked_u32_ptr(SPU_PARAM_BASE, BYTES);
    volatile uint32_t * const got  = ddr_checked_u32_ptr(READBACK_OFF, BYTES);
    for (size_t i = 0U; i < words; ++i) {
        want[i] = fpga_dma_chain_test_word((uint32_t) i);
        got[i]  = ~fpga_dma_chain_test_word((uint32_t) i);
    }
    const uint64_t ip_out = LMM_BASE_PHYS + (uint64_t) SPU_OUT_BASE;
    if (!fpga_p2_ddr_sync(READBACK_OFF, BYTES, false, "EARLY_SELFTEST") ||
        !fpga_dma_copy(DDR_BASE_PHYS + (uint64_t) SPU_PARAM_BASE, ip_out, BYTES, "EARLY_SELFTEST") ||
        !fpga_bw_launch({ g_dma2, ip_out, DDR_BASE_PHYS + (uint64_t) READBACK_OFF }, BYTES)) {
        return "selftest_transfer";
    }
    const long long t0   = now_us();
    int             done = 0;
    while ((done = fpga_dma2_poll(BYTES)) == 0 && now_us() - t0 <= g_dma_timeout_us) {
    }
    if (done != 1) {
        fpga_dma2_drain("early-load self-test");
        return "selftest_transfer";
    }
    if (!fpga_p2_ddr_sync(READBACK_OFF, BYTES, true, "EARLY_SELFTEST")) {
        return "selftest_transfer";
    }
    for (size_t i = 0U; i < words; ++i) {
        const uint32_t value = got[i];
        if (value != fpga_dma_chain_test_word((uint32_t) i)) {
            LOGE("early-load self-test mismatch word=%zu got=0x%08x want=0x%08x", i, value,
                 fpga_dma_chain_test_word((uint32_t) i));
            return "selftest_mismatch";
        }
    }
    return "ok";
}

// Chooses the tile order for the whole run; any unmet condition keeps the old one.
static void fpga_early_load_init(void) {
    const char * const next_env = getenv("FPGA_NEXT_LOAD");
    if (next_env && next_env[0] != '\0' && strcmp(next_env, "0") != 0 && strcmp(next_env, "1") != 0) {
        fpga_fatal("FPGA_NEXT_LOAD accepts only 0 or 1, got '%s'", next_env);
    }
    g_early_load_enabled = false;
    g_early_total        = {};
    const char * const env    = getenv("FPGA_EARLY_LOAD");
    const char *       reason = "ok";
    if (env && strcmp(env, "0") == 0) {
        reason = "disabled_by_env";
    } else if (env && env[0] != '\0' && strcmp(env, "1") != 0) {
        fpga_fatal("FPGA_EARLY_LOAD accepts only 0 or 1, got '%s'", env);
    } else if (!g_dual_weight_enabled) {
        reason = "dual_weight_off";
    } else if (!(g_zdma_chain_enabled && g_zdma_chain_scale)) {
        reason = "scale_chain_off";
    } else if (!(g_vpu_pingpong_supported && g_vpu_descriptor_supported && g_spu_q8_scale_stream_supported)) {
        reason = "vpu_feature_missing";
    } else {
        reason = fpga_early_open_dma2(&g_dma2, &g_dma2_fd);
        if (!reason) {
            fpga_bw_init_dma1(g_dma2);
            reason = fpga_early_load_self_test();
        }
    }
    g_early_load_enabled = strcmp(reason, "ok") == 0;
    g_early_was_enabled  = g_early_load_enabled;
    if (!g_early_load_enabled) {
        fpga_early_load_close();
    }
    fpga_log_line(true, "EARLY_LOAD_INIT", true, "enabled=%d reason=%s", g_early_load_enabled ? 1 : 0, reason);
    g_next_load_enabled = g_early_load_enabled && !(next_env && strcmp(next_env, "0") == 0);
    fpga_log_line(true, "NEXT_LOAD_INIT", true, "enabled=%d", g_next_load_enabled ? 1 : 0);
}

static inline void fpga_early_add(long long fpga_early_stats_t::*field, long long value) {
    g_early_graph.*field += value;
    g_early_total.*field += value;
}

static void fpga_early_log(const char * tag, const char * scope, const fpga_early_stats_t & s, bool on,
                           bool force_flush) {
    fpga_log_line(true, tag, force_flush,
                  "%son=%d early=%lld first=%lld geometry=%lld other=%lld load_to_start_us=%lld gap_us=%lld "
                  "late=%lld late_us=%lld act_early=%lld copy_us=%lld next_loaded=%lld next_used=%lld next_skip=%lld "
                  "next_mismatch=%lld next_wait_us=%lld",
                  scope, on ? 1 : 0, s.early, s.first, s.geometry, s.other, s.load_to_start_us, s.gap_us, s.late,
                  s.late_us, s.act_early, s.copy_us, s.next_loaded, s.next_used, s.next_skip, s.next_mismatch,
                  s.next_wait_us);
}

// fpga_p2_dma_pipeline_prepare_activation() into the ACT slot of the job's bank: channel 0 reads the
// loading tile's slot while the CPU fills the next one's.
static bool fpga_early_stage_act(fpga_tile_job_t & job, fpga_stage_totals_t * totals) {
    const uint32_t off = EARLY_ACT_DDR_BASE + (uint32_t) (job.bank & 1) * EARLY_ACT_SLOT_BYTES;
    if (!job.act_group || job.group_blocks <= 0 || job.group_beats <= 0 || job.act_bytes > EARLY_ACT_SLOT_BYTES ||
        !range_fits(off, job.act_bytes, ACT_BASE, ACT_END) || !ddr_range_fits(off, job.act_bytes)) {
        return false;
    }
    const long long prep0 = now_us();
    for (int gb = 0; gb < job.group_blocks; ++gb) {
        const block_q8_0_t & act = job.act_group[gb];
        for (int beat = 0; beat < VPU_BLOCK_BEATS; ++beat) {
            const uint32_t word_index = (uint32_t) gb * (uint32_t) VPU_BLOCK_BEATS + (uint32_t) beat;
            ddr_write_i8x16(off + word_index * 16U, act.qs + beat * VPU_NUM_LANES);
        }
    }
    mmio_fence();
    job.early_act_off = off;
    const long long elapsed = now_us() - prep0;
    if (totals) {
        totals->prep_act_pack_us += elapsed;
        totals->prep_us += elapsed;
    }
    return true;
}

// The register half of fpga_submit_q8_tile_job() for a tile whose data is in the load chain. Called once
// X is FREE/FREE; REG_BANK already selects Y and is not written here.
static bool fpga_early_prepare_job(fpga_tile_job_t & job, fpga_stage_totals_t * totals) {
    if (!fpga_p2_residency_job_still_valid(job)) {
        LOGE("P2_RESIDENCY_POST_SELECTION_FAIL job=%u tile=%u action=no_start_no_cpu_fallback", job.job_id,
             job.tile_id);
        return false;
    }
    vpu_wr32(REG_CTRL, CTRL_CLEAR_DONE);
    const uint32_t launch_mode =
        VPU_MODE_PACKED_Q8 | (g_spu_q8_scale_stream_supported ? VPU_MODE_P2_TWO_ROW : 0U) |
        (job.act_held ? VPU_MODE_ACT_HELD : 0U);
    configure_vpu(job.rows, job.group_beats, launch_mode);
    vpu_write_tile_descriptor(job, FPGA_SLOT_DMA_FILLING, FPGA_SLOT_FREE, 0x00000101U);
    if (g_p2_init_requested && !fpga_commit_p2_dma_filling_descriptor(job)) {
        return false;
    }

    long long scratch_dma_us = 0;
    if (job.p3_split_scale) {
        const int b = job.bank & 1;
        if (!job.p3_scratch_valid || !job.p3_act_group || job.group_blocks <= 0 || job.group_blocks > 64 ||
            job.scratch_bytes != fpga_p3_scratch_bytes(job.group_blocks) || job.scale_bytes > P3_BANK_BYTES) {
            LOGE("P3 submit invalid scale/scratch geometry job=%u tile=%u bank=%d", job.job_id, job.tile_id, b);
            return false;
        }
        if (!(job.act_bank_reused && job.p3_scratch_valid[b])) {
            const long long scratch_mmio_start = now_us();
            uint32_t words[32];
            const size_t n = job.scratch_bytes / sizeof(uint32_t);
            if (n == 0U || n > 32U ||
                !fpga_p3_pack_scratch_words(job.p3_act_group, job.group_blocks, words, n)) {
                LOGE("P3 SCRATCH MMIO packing failed job=%u tile=%u bank=%d words=%zu",
                     job.job_id, job.tile_id, b, n);
                return false;
            }
            const uint32_t base = SPU_SCRATCH_BASE + (uint32_t) b * P3_BANK_BYTES;
            for (size_t j = 0; j < n; ++j) vpu_wr32(base + (uint32_t) j * 4U, words[j]);
            mmio_fence();
            const uint32_t got = vpu_rd32(base + (uint32_t) (n - 1U) * 4U);
            if (got != words[n - 1U]) {
                LOGE("P3 SCRATCH MMIO readback mismatch job=%u tile=%u bank=%d word=%zu got=0x%08x want=0x%08x",
                     job.job_id, job.tile_id, b, n - 1U, got, words[n - 1U]);
                return false;
            }
            job.p3_scratch_valid[b] = true;
            scratch_dma_us = now_us() - scratch_mmio_start;
            if (totals) {
                totals->scratch_dma_us += scratch_dma_us;
                totals->scratch_bytes += (long long) job.scratch_bytes;
                ++totals->scratch_mmio_jobs;
            }
        }
    }

    job.dma_act_us              = 0;  // ACT, WEIGHT and SCALE are in the load chain
    job.dma_weight_us           = 0;
    job.dma_scale_us            = 0;
    job.spu_stream_count_before = vpu_rd32(REG_SPU_STREAM_COUNT);
    job.spu_stream_done_before  = vpu_rd32(REG_SPU_STREAM_DONE);
    job.spu_stream_out_before   = vpu_rd32(REG_SPU_STREAM_OUT);
    job.spu_stream_drop_before  = vpu_rd32(REG_SPU_STREAM_DROP);
    job.spu_stream_error_before = vpu_rd32(REG_SPU_STREAM_ERROR);
    const int bank_index = job.bank & 1;
    if (totals) {
        totals->bank_h2ip_us[bank_index] += scratch_dma_us;
        totals->bank_jobs[bank_index]++;
        totals->activation_bytes += job.act_bank_reused ? 0 : job.act_bytes;
        totals->scale_bytes += job.scale_bytes;  // WEIGHT counts as prefetched, as in the old order
        totals->result_bytes += job.spu_result_bytes;
        totals->vpu_runs++;
    }

    vpu_write_tile_descriptor(job, FPGA_SLOT_COMPUTING, FPGA_SLOT_FREE, 0x00000101U);
    return true;
}

// The launch half of fpga_submit_q8_tile_job().
static bool fpga_early_start_job(fpga_tile_job_t & job, fpga_stage_totals_t * totals) {
    if (!job.early_loaded) {
        LOGE("early START without an early load job=%u tile=%u", job.job_id, job.tile_id);
        return false;
    }
    mmio_fence();
    const long long ip_start_ns = monotonic_now_ns();
    vpu_wr32(REG_CTRL, CTRL_START);
    mmio_fence();
    job.event_launch_us = monotonic_now_us();
    fpga_ip_timer_observe(job, ip_start_ns);
    if (totals && job.handoff_prev_output_ready_us > 0 && job.event_launch_us >= job.handoff_prev_output_ready_us) {
        totals->scheduler_output_to_launch_us += job.event_launch_us - job.handoff_prev_output_ready_us;
        totals->scheduler_handoffs++;
    }
    if (totals && job.handoff_prev_retire_us > 0 && job.event_launch_us >= job.handoff_prev_retire_us) {
        totals->scheduler_retire_to_launch_us += job.event_launch_us - job.handoff_prev_retire_us;
    }
    if (totals && job.event_launch_us > 0 &&
        (totals->first_ip_launch_mono_us == 0 || job.event_launch_us < totals->first_ip_launch_mono_us)) {
        totals->first_ip_launch_mono_us = job.event_launch_us;
    }

    if (job.weight_prefetched) ++g_p2_weight_prefetch_consumed;
    if (job.scale_prefetched) ++g_zdma_chain_scale_consumed;
    return true;
}

// fpga_wait_and_drain_q8_tile_job() up to SPU finality, then SPU quiescence. No SPU_OUT DMA and no
// descriptor write: no register may be written before channel 2 has copied the result.
static bool fpga_early_take_done(fpga_tile_job_t &     job,
                                 fpga_stage_totals_t * totals,
                                 const char *          tensor_name,
                                 int                   layer_id,
                                 int64_t               k,
                                 int64_t               n,
                                 int64_t               m) {
    const long long drain_start = now_us();
    if (job.output_dma_ready || job.hardware_released || job.result_consumed) {
        LOGE("P2 result ownership violation before drain job=%u", job.job_id);
        return false;
    }
    uint32_t vpu_status = 0;
    if (!wait_vpu_done(&vpu_status)) {
        LOGE(
            "VPU failed tensor=%s layer=%d shape=K%lld_N%lld_M%lld tile=%u job=%u bank=%d attempt=%d status=0x%08x "
            "progress=0x%08x",
            tensor_name ? tensor_name : "?", layer_id, (long long) k, (long long) n, (long long) m, job.tile_id,
            job.job_id, job.bank, 0, vpu_status, vpu_rd32(REG_PROGRESS));
        return false;
    }
    if (!vpu_verify_done_job(job, vpu_status)) {
        return false;
    }
    if (!wait_spu_stream_outputs(job, true)) {
        g_pl_scale_stream_drops += (long long) (vpu_rd32(REG_SPU_STREAM_DROP) - job.spu_stream_drop_before);
        g_pl_scale_stream_errors += (long long) (vpu_rd32(REG_SPU_STREAM_ERROR) - job.spu_stream_error_before);
        return false;
    }
    const long long drain_wait_us = now_us() - drain_start;
    if (totals) {
        totals->drain_wait_us += drain_wait_us;
        if (drain_wait_us > 5) ++totals->drain_wait_jobs;
    }
    if (job.p3_split_scale) {
        const long long lock_start = now_us();
        while (true) {
            const uint32_t status = vpu_rd32(REG_P3_STREAM_STATUS);
            if ((status & P3_STATUS_SPLIT_ENABLE) == 0U || now_us() - lock_start > P3_LOCK_WAIT_TIMEOUT_US) {
                LOGE("P3 drain lock/mode failure job=%u tile=%u bank=%d status=0x%08x",
                     job.job_id, job.tile_id, job.bank, status);
                return false;
            }
            if ((status & P3_STATUS_LOCK_VALID) == 0U) break;
        }
        if (totals) ++totals->p3_jobs;
    }
    job.event_spu_finality_us = monotonic_now_us();
    if (totals && job.event_spu_finality_us > totals->last_ip_output_ready_mono_us) {
        totals->last_ip_output_ready_mono_us = job.event_spu_finality_us;
    }
    return wait_spu_stream_quiescent("early drain", false, true);
}

enum fpga_early_step_t { EARLY_WAIT_X, EARLY_COPY_X, EARLY_DONE };
enum fpga_early_result_t { EARLY_FAIL, EARLY_NOT_YET, EARLY_PROGRESS };

struct fpga_early_ctx_t {
    fpga_tile_job_t *             x;          // computing; its result leaves on channel 2
    fpga_tile_job_t *             y;          // being loaded and set up; nullptr = the next matmul's tile, load only
    int                           load_bank;  // REG_BANK during the load
    fpga_p2_prefetch_read_ctx_t * read;       // host work of the old order: the tile before X
    fpga_p2_prefetch_read_ctx_t * x_read;     // X's own result, read once it is in DDR; nullptr = left to the caller
    fpga_stage_totals_t *         totals;
    const char *                  tensor_name;
    int                           layer_id;
    int64_t                       k, n, m;
    fpga_early_step_t             step           = EARLY_WAIT_X;
    long long                     status_read_ns = 0;  // previous REG_STATUS read of the hook
    long long                     copy_start_us  = 0;
    long long                     x_read_end_us  = 0;  // monotonic; 0 = the hook did not finish x_read
};

// One step of taking X and setting up Y. Without blocking, REG_STATUS is read only once X can be done and
// at most once per microsecond: every read on the register port costs the WEIGHT stream a few cycles.
static fpga_early_result_t fpga_early_step(fpga_early_ctx_t & c, bool blocking) {
    fpga_tile_job_t & x = *c.x;
    const uint32_t result_bytes = (uint32_t) x.spu_result_bytes;
    const uint32_t result_off   = EARLY_RESULT_OFF + (uint32_t) (x.bank & 1) * EARLY_RESULT_SLOT_BYTES;
    if (c.step == EARLY_WAIT_X) {
        if (!blocking) {
            const long long now_ns = monotonic_now_ns();
            if (now_ns / 1000 - x.event_launch_us < x.ip_compute_us || now_ns - c.status_read_ns < 1000) {
                return EARLY_NOT_YET;
            }
            c.status_read_ns = now_ns;
            if ((vpu_rd32(REG_STATUS) & (STATUS_DONE | STATUS_ERROR)) == 0U) {
                return EARLY_NOT_YET;
            }
        }
        if (!fpga_early_take_done(x, c.totals, c.tensor_name, c.layer_id, c.k, c.n, c.m)) {
            return EARLY_FAIL;
        }
        const long long setup_start = now_us();
        const fpga_bw_channel_t ch2 = { g_dma2, LMM_BASE_PHYS + (uint64_t) SPU_OUT_BASE,
                                        DDR_BASE_PHYS + (uint64_t) (SPU_OUT_BASE + result_off) };
        if (!ddr_range_fits(SPU_OUT_BASE + result_off, result_bytes) || !fpga_bw_launch(ch2, result_bytes)) {
            LOGE("ZDMA ch2 result copy did not start job=%u bytes=%u", x.job_id, result_bytes);
            return EARLY_FAIL;
        }
        c.copy_start_us = now_us();
        if (g_token_timing.active) {
            g_zdma_split[3].setup_us += c.copy_start_us - setup_start;
        }
        c.step = EARLY_COPY_X;
        return EARLY_PROGRESS;
    }
    if (c.step == EARLY_COPY_X) {
        int done = fpga_dma2_poll(result_bytes);
        if (done == 0) {
            if (!blocking) {
                return EARLY_NOT_YET;
            }
            const long long wait_start = now_us();
            while ((done = fpga_dma2_poll(result_bytes)) == 0 && now_us() - c.copy_start_us <= g_dma_timeout_us) {
            }
            if (g_token_timing.active) {
                g_zdma_split[3].wait_us += now_us() - wait_start;
            }
        }
        if (done != 1) {
            if (done == 0) {
                LOGE("ZDMA ch2 completion timeout job=%u bytes=%u ctrl2=0x%08x", x.job_id, result_bytes,
                     g_dma2->ZDMA_CH_CTRL2);
            }
            return EARLY_FAIL;
        }
        const long long copy_us = now_us() - c.copy_start_us;
        if (!fpga_p2_ddr_sync(SPU_OUT_BASE + result_off, result_bytes, true, "SPU_OUT")) {
            return EARLY_FAIL;
        }
        x.result_ddr_off = result_off;
        x.dma_result_us  = copy_us;
        fpga_early_add(&fpga_early_stats_t::copy_us, copy_us);
        if (g_token_timing.active) {
            ++g_zdma_split[3].desc;
            g_zdma_split[3].bytes += (long long) result_bytes;
            ++g_token_timing.zdma_descriptors;
            ++g_token_timing.zdma_result_descriptors;
            g_token_timing.zdma_bytes += result_bytes;
        }
        const int bank_index = x.bank & 1;
        if (c.totals) {
            c.totals->dma_result_us += x.dma_result_us;
            c.totals->ip_compute_us += x.ip_compute_us;
            c.totals->bank_compute_us[bank_index] += x.ip_compute_us;
            c.totals->bank_ip2host_us[bank_index] += x.dma_result_us;
        }
        x.output_dma_ready = true;
        // X first: its FREE/FREE write carries X's JOB_ID, and Y's must be the last one.
        if (!fpga_release_pl_scaled_q8_tile_job(x, true, c.load_bank) ||
            (c.y && !fpga_early_prepare_job(*c.y, c.totals))) {
            return EARLY_FAIL;
        }
        c.step = EARLY_DONE;
        return EARLY_PROGRESS;
    }
    return EARLY_PROGRESS;
}

// Channel-0 poll hook: X and Y first, then the host work of the old order (ADMIT, reads, store, ACT).
static bool fpga_early_poll(void * context, long long elapsed_us) {
    fpga_early_ctx_t & c = *static_cast<fpga_early_ctx_t *>(context);
    if (c.step != EARLY_DONE) {
        const fpga_early_result_t r = fpga_early_step(c, false);
        if (r == EARLY_FAIL) return false;
        if (r == EARLY_PROGRESS) return true;
    } else if (c.x_read && (!c.read->job || c.read->done)) {
        const bool ok = fpga_p2_prefetch_read_poll_chunked(c.x_read, elapsed_us);
        if (c.x_read->done && c.x_read_end_us == 0) {
            c.x_read_end_us = monotonic_now_us();
        }
        return ok;
    }
    return fpga_p2_prefetch_read_poll_chunked(c.read, elapsed_us);
}

// Loads job's WEIGHT halves and the channel-0 extras while c.x computes and leaves on channel 2. load_end_us
// receives the time both channels were done.
static bool fpga_early_run_load(const fpga_tile_job_t & job, const fpga_dma_seg_t * segs, size_t seg_count,
                                fpga_early_ctx_t & c, long long * load_end_us) {
    // REG_BANK = job's bank is read back before either channel writes (bank select and data use different ports).
    const uint32_t want_bank = (uint32_t) (job.bank & 1) * 3U;
    vpu_select_banks(job.bank, job.bank);
    const uint32_t rb_pre = vpu_rd32(REG_BANK);
    if ((rb_pre & 3U) != want_bank) {
        LOGE("early load REG_BANK readback mismatch phase=pre want=0x%x got=0x%08x job=%u", want_bank, rb_pre,
             job.job_id);
        return false;
    }
    const fpga_dma_poll_hook_t hook = { fpga_early_poll, &c };
    const long long t0 = now_us();
    bool ok = fpga_dual_weight_transfer(job, segs, seg_count, "PREFETCH_W", &hook);
    const long long dt = now_us() - t0;
    *load_end_us = monotonic_now_us();
    if (ok && c.step != EARLY_DONE) {
        fpga_early_add(&fpga_early_stats_t::late, 1);
        const long long late_start = now_us();
        while (ok && c.step != EARLY_DONE) {
            ok = fpga_early_step(c, true) != EARLY_FAIL;
        }
        fpga_early_add(&fpga_early_stats_t::late_us, now_us() - late_start);
    }
    if (!ok) {
        fpga_dma2_drain("early load failure");
        return false;
    }
    const uint32_t rb_post = vpu_rd32(REG_BANK);
    if ((rb_post & 3U) != want_bank) {
        LOGE("early load REG_BANK readback mismatch phase=post want=0x%x got=0x%08x job=%u", want_bank, rb_post,
             job.job_id);
        return false;
    }
    size_t even_bytes = 0U, odd_bytes = 0U;
    fpga_dual_weight_split_bytes(job, &even_bytes, &odd_bytes);
    ++g_zdma_chain_jobs;
    g_zdma_chain_segments += (long long) seg_count + 1;
    g_zdma_chain_bytes += (uint64_t) even_bytes;
    for (size_t i = 0U; i < seg_count; ++i) {
        g_zdma_chain_bytes += (uint64_t) segs[i].bytes;
    }
    ++g_zdma_chain_scale_prefetched;
    ++g_p2_weight_prefetch_jobs;
    g_p2_weight_prefetch_bytes += (uint64_t) job.weight_bytes;
    g_p2_weight_prefetch_dma_us += dt;
    return true;
}

// Loads Y = ready.job (WEIGHT, SCALE, ACT) while X = running computes. On success X is released, X's result
// is in DDR and Y is STARTed. load_end_us receives the time both channels were done.
static bool fpga_early_load_dma(fpga_p2_dma_pipeline_lookahead_t & ready, fpga_tile_job_t & running,
                                fpga_p2_prefetch_read_ctx_t * read_ctx, fpga_stage_totals_t * totals,
                                const char * tensor_name, int layer_id, int64_t k, int64_t n, int64_t m,
                                long long * load_end_us) {
    fpga_tile_job_t & job = ready.job;
    const int run_bank = running.bank & 1;
    if (!ready.valid || ready.consumed || ready.worker_submitted || ready.worker1_submitted ||
        ready.worker2_submitted || job.weight_prefetched || job.scale_prefetched || job.weight_bank_reused ||
        (job.bank & 1) == run_bank || job.weight_bytes == 0U || running.hardware_released ||
        !(job.p2_residency_hit ?
              fpga_p2_residency_job_still_valid(job) :
              fpga_p2_dma_pipeline_slot_ranges(job.weight_src_off, job.scale_src_off, job.weight_bytes,
                                               job.scale_bytes))) {
        LOGE("early load precondition failed job=%u tile=%u", job.job_id, job.tile_id);
        return false;
    }
    if (!job.act_bank_reused && job.early_act_off == 0U && !fpga_early_stage_act(job, totals)) {
        LOGE("early load ACT staging failed job=%u tile=%u", job.job_id, job.tile_id);
        return false;
    }
    // Channel-0 extras; fpga_dual_weight_transfer() puts the even WEIGHT half before them.
    fpga_dma_seg_t segs[ZDMA_CHAIN_MAX];
    size_t         seg_count = 0U;
    segs[seg_count++] = { DDR_BASE_PHYS + (uint64_t) job.scale_src_off,
                          LMM_BASE_PHYS + (uint64_t) SPU_PARAM_BASE + (uint64_t) (job.bank & 1) * P3_BANK_BYTES,
                          job.scale_bytes, 2U };
    if (!job.act_bank_reused) {
        segs[seg_count++] = { DDR_BASE_PHYS + (uint64_t) job.early_act_off, LMM_BASE_PHYS + (uint64_t) ACT_BASE,
                              job.act_bytes, 0U };
    }
    fpga_early_ctx_t c = { &running, &job, job.bank, read_ctx, nullptr, totals, tensor_name, layer_id, k, n, m };
    if (!fpga_early_run_load(job, segs, seg_count, c, load_end_us)) {
        return false;
    }
    job.weight_prefetched = true;
    job.scale_prefetched  = true;
    job.early_loaded      = true;
    if (!job.act_bank_reused) fpga_early_add(&fpga_early_stats_t::act_early, 1);
    // Y starts here, before any host work that is left.
    job.handoff_prev_output_ready_us = running.event_spu_finality_us;
    job.handoff_prev_retire_us       = running.event_retire_us;
    return fpga_early_start_job(job, totals);
}

// ----- the first tile of the next matmul -----
// The first tile of g_next_src0 as a load into the bank x does not use: 1 = filled in, 0 = nothing to load,
// -1 = broken residency metadata. No job id and no register is used here.
static int fpga_next_load_prepare(fpga_tile_job_t & job, const fpga_tile_job_t & x) {
    const struct ggml_tensor * const src0 = g_next_src0;
    if (!src0 || x.spu_result_bytes > EARLY_RESULT_SLOT_BYTES) {
        return 0;
    }
    const int64_t nb           = src0->ne[0] / VPU_QK8_0;
    const int     rows         = (int) std::min<int64_t>(g_vpu_max_rows, src0->ne[1]);
    const int     group_blocks = rows > 0 && nb > 0 && nb <= INT_MAX ? packed_q8_group_blocks_for_rows(rows, (int) nb) : 0;
    const int     group_beats  = group_blocks * VPU_BLOCK_BEATS;
    size_t        weight_bytes = 0U, scale_bytes = 0U, pairs = 0U, words_per_pair = 0U, scale_entries = 0U;
    uint32_t      slot         = P2_WEIGHT_RESIDENCY_NO_SLOT;
    if (group_blocks > 0 && g_p2_weight_residency_enabled &&
        fpga_p2_dma_pipeline_geometry((size_t) rows, (size_t) group_blocks, group_beats, &weight_bytes, &scale_bytes,
                                      &pairs, &words_per_pair, &scale_entries, true) &&
        pairs >= 2U && scale_bytes <= P3_BANK_BYTES) {
        slot = fpga_p2_residency_lookup(src0, 0, rows, 0, group_blocks, group_beats);
    }
    if (slot == P2_WEIGHT_RESIDENCY_INVALID_SLOT) {
        LOGE("P2_RESIDENCY_HOST_METADATA_FAIL next_load tensor=%s action=no_dma", src0->name);
        return -1;
    }
    if (slot == P2_WEIGHT_RESIDENCY_NO_SLOT) {
        fpga_early_add(&fpga_early_stats_t::next_skip, 1);
        return 0;
    }
    const fpga_p2_resident_tile_t & resident = g_p2_resident_tiles[slot];
    job                    = {};
    job.bank               = 1 - (x.bank & 1);
    job.tile_id            = (uint32_t) job.bank;
    job.src0               = src0;
    job.rows               = rows;
    job.group_blocks       = group_blocks;
    job.group_beats        = group_beats;
    job.weight_bytes       = weight_bytes;
    job.scale_bytes        = scale_bytes;
    job.p3_split_scale     = true;
    job.weight_src_off     = resident.qs_off;
    job.scale_src_off      = resident.scale_off;
    job.p2_residency_hit   = true;
    job.p2_residency_slot  = slot;
    job.p2_residency_epoch = resident.epoch;
    job.p2_residency_seal  = resident.seal;
    return 1;
}

// Loads next while X, the last tile of this matmul, computes. W is the tile before X when its result is still
// unread, else nullptr. On success both results are read and g_next_load names the tile in the idle bank.
static bool fpga_next_load_dma(const fpga_tile_job_t & next, fpga_tile_job_t & x, fpga_tile_job_t * w,
                               std::vector<float> & accum, fpga_stage_totals_t * totals, const char * tensor_name,
                               int layer_id, int64_t k, int64_t n, int64_t m) {
    if (!fpga_p2_residency_job_still_valid(next) || x.output_dma_ready || x.hardware_released) {
        LOGE("next load precondition failed tensor=%s x_job=%u", next.src0->name, x.job_id);
        return false;
    }
    if (next.group_beats != x.group_beats) {
        // The WEIGHT write path takes its geometry from this register; X latched its own at START.
        vpu_wr32(REG_COL_BEATS, (uint32_t) next.group_beats);
        mmio_fence();
        const uint32_t got = vpu_rd32(REG_COL_BEATS);
        if (got != (uint32_t) next.group_beats) {
            LOGE("next load REG_COL_BEATS readback mismatch want=%d got=%u x_job=%u", next.group_beats, got, x.job_id);
            return false;
        }
    }
    const fpga_dma_seg_t scale = { DDR_BASE_PHYS + (uint64_t) next.scale_src_off,
                                   LMM_BASE_PHYS + (uint64_t) SPU_PARAM_BASE +
                                       (uint64_t) (next.bank & 1) * P3_BANK_BYTES,
                                   next.scale_bytes, 2U };
    fpga_p2_prefetch_read_ctx_t w_read = { w, &accum, totals, false, true };
    fpga_p2_prefetch_read_ctx_t x_read = { &x, &accum, totals, false, true };
    fpga_early_ctx_t c = { &x, nullptr, next.bank, &w_read, &x_read, totals, tensor_name, layer_id, k, n, m };
    long long load_end_us = 0;
    if (!fpga_early_run_load(next, &scale, 1U, c, &load_end_us)) {
        return false;
    }
    if (c.x_read_end_us > 0) {
        fpga_early_add(&fpga_early_stats_t::next_wait_us, load_end_us - c.x_read_end_us);
    }
    if (!fpga_p2_prefetch_read_complete(w_read) || !fpga_p2_prefetch_read_complete(x_read)) {
        return false;
    }
    g_next_load = next;
    fpga_early_add(&fpga_early_stats_t::next_loaded, 1);
    return true;
}

static void fpga_next_load_mismatch(const fpga_tile_job_t & next, const char * reason) {
    fpga_early_add(&fpga_early_stats_t::next_mismatch, 1);
    fpga_log_line(true, "NEXT_LOAD", true, "mismatch=%s tensor=%s bank=%d action=normal_load", reason, next.src0->name,
                  next.bank);
}

// Start of every FPGA matmul: hands over the preloaded tile and clears the record.
static fpga_tile_job_t fpga_next_load_take(const struct ggml_tensor * src0) {
    const fpga_tile_job_t next = g_next_load;
    g_next_load = {};
    if (next.src0 && next.src0 != src0) {
        fpga_next_load_mismatch(next, "tensor");
        return {};
    }
    return next;
}

// True if the bank already holds exactly the WEIGHT and SCALE that job would load.
static bool fpga_next_load_use(const fpga_tile_job_t & next, const fpga_tile_job_t & job) {
    const bool same =
        job.src0 == next.src0 && job.bank == next.bank && job.row0 == 0 && job.k_block0 == 0 && job.col == 0 &&
        job.rows == next.rows && job.group_blocks == next.group_blocks && job.group_beats == next.group_beats &&
        job.weight_src_off == next.weight_src_off && job.weight_bytes == next.weight_bytes &&
        job.scale_src_off == next.scale_src_off && job.scale_bytes == next.scale_bytes && job.p3_split_scale &&
        job.p2_residency_hit && job.p2_residency_slot == next.p2_residency_slot &&
        job.p2_residency_epoch == next.p2_residency_epoch && job.p2_residency_seal == next.p2_residency_seal;
    if (!same) {
        fpga_next_load_mismatch(next, "tile");
        return false;
    }
    fpga_early_add(&fpga_early_stats_t::next_used, 1);
    return true;
}

// ===== 11. Scheduler =====

static void store_dst_value(const struct ggml_tensor * dst, int64_t row, int64_t col, float value) {
    char *       base   = (char *) dst->data;
    const size_t offset = (size_t) row * dst->nb[0] + (size_t) col * dst->nb[1];
    memcpy(base + offset, &value, sizeof(value));
}

static inline void p2_cycle_mark(int phase, long long * last) {
    if (*last == 0) return;
    const long long t = now_us();
    g_p2_cycle_us[phase] += t - *last;
    *last = t;
}

static bool fpga_hw_q8_0_matmul_dma_to_ip_pipelined(const struct ggml_tensor *        src0,
                                                    const struct ggml_tensor *        dst,
                                                    const std::vector<block_q8_0_t> & act_blocks_all,
                                                    fpga_stage_totals_t *             totals,
                                                    const char *                      tensor_name,
                                                    int                               layer_id,
                                                    int64_t                           k,
                                                    int64_t                           n,
                                                    int64_t                           m,
                                                    int64_t                           nb,
                                                    std::vector<float> &              accum) {
    fpga_p2_residency_build_tensor(src0, n, nb);

    // The matmul before may have loaded this one's first tile; that tile then keeps its bank.
    fpga_tile_job_t next_load         = fpga_next_load_take(m == 1 ? src0 : nullptr);
    uint32_t        tile_id           = next_load.src0 ? (uint32_t) next_load.bank : 0U;
    fpga_tile_job_t slots[2]          = {};
    fpga_tile_job_t * running        = nullptr;
    fpga_tile_job_t * unread         = nullptr;  // tile before the last one, when its result is left to the next load
    long long reused_jobs = 0;
    uint64_t avoided_weight_bytes = 0;
    const bool overlap_results = g_vpu_descriptor_supported;
    // Both banks retain the same complete decode vector across row tiles.
    // The largest row tile sets the tightest single-group result limit.
    // A held activation needs neither the ACT banks nor SCRATCH, for any K group.
    const bool reuse_act = g_act_held || (m == 1 &&
        n > 0 && nb > 0 && nb <= INT_MAX && g_vpu_max_rows > 0 &&
        packed_q8_group_blocks_for_rows((int) std::min<int64_t>(g_vpu_max_rows, n), (int) nb) == nb);
    bool act_bank_valid[2] = { g_act_held, g_act_held };
    bool p3_scratch_valid[2] = { g_act_held, g_act_held };
    const uint32_t p3_reject_before = g_p3_matmul_active ? vpu_rd32(REG_P3_REJECT_COUNT) : 0U;
    // B's input DMA does not touch A's result window; A is consumed before B is drained.
    static_assert(ACT_END <= SPU_OUT_BASE && WEIGHT_END <= SPU_OUT_BASE &&
                      SPU_OUT_END <= SPU_PARAM_BASE,
                  "result overlap requires disjoint input/output DDR windows");

    // Decode results go straight into dst.
    float * const decode_dst = m == 1 ? static_cast<float *>(dst->data) : nullptr;
    // Prompt columns retain their established staging/bank-reuse loop.
    const bool can_carry_to_row = overlap_results && m == 1;

    const bool pipeline_route = g_p2_pack_dma_pipeline_enabled && m == 1;
    // The lookahead spans K and row loops; it may hold the first tile of the next row.
    fpga_p2_dma_pipeline_lookahead_t lookahead = {};
    fpga_p2_dma_pipeline_scope_guard pipeline_guard{ &lookahead };
    const bool weight_prefetch = pipeline_route && overlap_results;
    const bool early_on = g_early_load_enabled && weight_prefetch;
    long long last_load_end_us = 0;  // monotonic; 0 = no load to measure from
    fpga_p2_dma_pipeline_lookahead_t ready = {};

    for (int64_t row0 = 0; row0 < n; row0 += g_vpu_max_rows) {
        const int rows = (int) std::min<int64_t>(g_vpu_max_rows, n - row0);
        if (!decode_dst) {
            accum.assign((size_t) (m * rows), 0.0f);
        }

        for (int64_t ib0 = 0; ib0 < nb;) {
            const int remaining_blocks = (int) (nb - ib0);
            const int group_blocks     = packed_q8_group_blocks_for_rows(rows, remaining_blocks);
            const int group_beats      = group_blocks * VPU_BLOCK_BEATS;

            // Staging identity is reset per tile/tensor and on error.
            fpga_prompt_weight_staging_t staging;
            const auto admit_next_tile = [&](const fpga_tile_job_t & current) {
                if (!pipeline_route || lookahead.valid || current.weight_bank_reused ||
                    current.weight_bytes > P2_PIPELINE_WEIGHT_SLOT_BYTES ||
                    current.scale_bytes > P2_PIPELINE_SCALE_SLOT_BYTES || current.scale_bytes > P2_PIPELINE_PL_SCALE_BYTES ||
                    (!current.p2_residency_hit &&
                     current.weight_src_off != WEIGHT_BASE +
                                                   (current.tile_id & 1U) * P2_PIPELINE_WEIGHT_SLOT_BYTES)) {
                    return true;
                }
                int64_t next_col = current.col + 1;
                int64_t next_k   = current.k_block0;
                int64_t next_row0 = current.row0;
                int     next_rows  = current.rows;
                if (next_col >= m) {
                    next_col = 0;
                    next_k += current.group_blocks;
                }
                if (next_k >= nb) {
                    const int64_t candidate_row0 = current.row0 + current.rows;
                    if (candidate_row0 >= n) {
                        return true;
                    }
                    next_row0 = candidate_row0;
                    next_rows = (int) std::min<int64_t>(g_vpu_max_rows, n - candidate_row0);
                    if (!can_carry_to_row) {
                        return true;
                    }
                    next_k = 0;
                }
                const int next_group_blocks = packed_q8_group_blocks_for_rows(next_rows, (int) (nb - next_k));
                const int next_group_beats  = next_group_blocks * VPU_BLOCK_BEATS;
                const uint32_t next_tile_id = current.tile_id + 1U;
                const uint32_t next_slot = next_tile_id & 1U;
                const uint32_t next_weight_off = WEIGHT_BASE + next_slot * P2_PIPELINE_WEIGHT_SLOT_BYTES;
                const uint32_t next_scale_off  = SPU_PARAM_BASE + next_slot * P2_PIPELINE_SCALE_SLOT_BYTES;
                const block_q8_0_t * next_act = &act_blocks_all[(size_t) (next_col * nb + next_k)];
                size_t next_weight_bytes = 0U;
                size_t next_scale_bytes = 0U;
                size_t next_pairs = 0U;
                size_t next_words_per_pair = 0U;
                size_t next_scale_entries = 0U;
                if (!fpga_p2_dma_pipeline_geometry((size_t) next_rows, (size_t) next_group_blocks, next_group_beats,
                                                   &next_weight_bytes, &next_scale_bytes, &next_pairs,
                                                   &next_words_per_pair, &next_scale_entries, g_p3_matmul_active) ||
                    next_pairs < 2U) {
                    return true;
                }
                (void) next_scale_bytes;
                (void) next_words_per_pair;
                (void) next_scale_entries;
                return fpga_p2_dma_pipeline_admit(
                    lookahead, src0, src0->data, next_act, next_row0, next_rows, next_k, next_group_blocks,
                    next_col, next_tile_id, (int) next_slot, totals, next_weight_off, next_scale_off);
            };
            // Bank weight contents are unknown at the start of each row/K tile.
            bool weight_bank_loaded[2] = { false, false };
            for (int64_t col = 0; col < m; ++col) {
                const long long cp_top = (g_p2_cycle_phases_enabled && weight_prefetch) ? now_us() : 0;
                long long cp_last = cp_top;
                const int            bank      = (int) (tile_id & 1U);
                fpga_tile_job_t &    prepared  = slots[bank];
                const block_q8_0_t * act_group = &act_blocks_all[(size_t) (col * nb + ib0)];

                bool pipeline_prepared = false;
                if (weight_prefetch && ready.valid && !ready.consumed) {
                    if (ready.job.tile_id != tile_id ||
                        !fpga_p2_dma_pipeline_consume(ready, prepared, totals, src0, src0->data, row0, rows, ib0,
                                                      group_blocks, col, tile_id)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    pipeline_prepared = true;
                } else if (weight_prefetch && lookahead.valid) {
                    LOGE("P2 WEIGHT prefetch invariant: lookahead without ready tile=%u", tile_id);
                    fpga_p2_dma_pipeline_invalidate(&lookahead);
                    return false;
                } else if (!weight_prefetch && lookahead.valid) {
                    if (lookahead.job.tile_id != tile_id ||
                        !fpga_p2_dma_pipeline_consume(lookahead, prepared, totals, src0, src0->data, row0, rows, ib0,
                                                      group_blocks, col, tile_id)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    pipeline_prepared = true;
                } else {
                    size_t pipeline_weight_bytes = 0U;
                    size_t pipeline_scale_bytes = 0U;
                    size_t pipeline_pairs = 0U;
                    size_t pipeline_words_per_pair = 0U;
                    size_t pipeline_scale_entries = 0U;
                    const bool use_pipeline_slots =
                        pipeline_route &&
                        fpga_p2_dma_pipeline_geometry((size_t) rows, (size_t) group_blocks, group_beats,
                                                      &pipeline_weight_bytes, &pipeline_scale_bytes, &pipeline_pairs,
                                                      &pipeline_words_per_pair, &pipeline_scale_entries, g_p3_matmul_active) &&
                        pipeline_pairs >= 2U;
                    const uint32_t stage_slot = tile_id & 1U;
                    if (!fpga_prepare_q8_tile_job(
                            prepared, src0, src0->data, act_group, row0, rows, ib0, group_blocks, col,
                            tile_id, bank, totals, m > 1 ? &staging : nullptr,
                            use_pipeline_slots ? WEIGHT_BASE + stage_slot * P2_PIPELINE_WEIGHT_SLOT_BYTES : WEIGHT_BASE,
                            use_pipeline_slots ? SPU_PARAM_BASE + stage_slot * P2_PIPELINE_SCALE_SLOT_BYTES :
                                                  SPU_PARAM_BASE)) {
                        return false;
                    }
                }

                if (!weight_prefetch || !pipeline_prepared) {
                    prepared.weight_prefetched = false;
                    prepared.scale_prefetched  = false;
                }
                if (next_load.src0) {
                    prepared.weight_prefetched = prepared.scale_prefetched = fpga_next_load_use(next_load, prepared);
                    next_load.src0 = nullptr;
                }
                prepared.weight_bank_reused = m > 1 && weight_bank_loaded[bank];
                prepared.act_bank_reused = reuse_act && act_bank_valid[bank];
                prepared.act_held = g_act_held;
                prepared.p3_scratch_valid = p3_scratch_valid;
                prepared.dst_rows = decode_dst ? decode_dst + row0 : nullptr;

                // Work the prefetch DMA wait can hide: admit the tile after ready, stage ready's activation
                // (this job's ACT DMA is already done).
                const auto host_work = [&](int step) {
                    const bool have_ready = ready.valid && !ready.consumed;
                    if (step == P2HW_ADMIT) {
                        return !have_ready || admit_next_tile(ready.job);
                    }
                    if (early_on) {
                        // Ready's ACT goes out in its own load chain; stage the tile after it.
                        if (!lookahead.valid || reuse_act || lookahead.job.early_act_off != 0U) {
                            return true;
                        }
                        return fpga_early_stage_act(lookahead.job, totals);
                    }
                    if (!have_ready || (reuse_act && act_bank_valid[ready.job.bank & 1])) {
                        return true;
                    }
                    ready.job.act_staged = fpga_p2_dma_pipeline_prepare_activation(ready.job, totals);
                    return ready.job.act_staged;
                };
                const auto attach_host_work = [&](fpga_p2_prefetch_read_ctx_t & ctx) {
                    ctx.host_work = [](void * context, int step) {
                        return (*static_cast<decltype(host_work) *>(context))(step);
                    };
                    ctx.host_context = const_cast<void *>(static_cast<const void *>(&host_work));
                };
                // Loads ready (Y) while prepared (X) computes; both must have the same COL_BEATS.
                const auto load_next = [&](fpga_p2_prefetch_read_ctx_t & read_ctx) {
                    if (ready.job.group_beats != prepared.group_beats) {
                        ++g_p2_weight_prefetch_skip_geometry;
                        last_load_end_us = 0;
                        return true;
                    }
                    if (last_load_end_us > 0) {
                        fpga_early_add(&fpga_early_stats_t::gap_us, monotonic_now_us() - last_load_end_us);
                    }
                    if (early_on && ready.job.p3_split_scale && ready.job.scale_bytes > 0U &&
                        ready.job.scale_bytes <= P3_BANK_BYTES &&
                        prepared.spu_result_bytes <= EARLY_RESULT_SLOT_BYTES) {
                        ready.job.act_bank_reused  = reuse_act && act_bank_valid[ready.job.bank & 1];
                        ready.job.act_held         = g_act_held;
                        ready.job.p3_scratch_valid = p3_scratch_valid;
                        return fpga_early_load_dma(ready, prepared, &read_ctx, totals, tensor_name, layer_id, k, n, m,
                                                   &last_load_end_us);
                    }
                    const bool ok = fpga_p2_weight_prefetch_dma(ready, prepared, &read_ctx);
                    last_load_end_us = monotonic_now_us();
                    return ok;
                };
                // Which order this tile was started in, and how long it waited after its load.
                const auto count_started_tile = [&]() {
                    if (prepared.weight_prefetched && last_load_end_us > 0) {
                        fpga_early_add(&fpga_early_stats_t::load_to_start_us, prepared.event_launch_us - last_load_end_us);
                    }
                    fpga_early_add(prepared.early_loaded ? &fpga_early_stats_t::early :
                                   !running ? &fpga_early_stats_t::first :
                                   running->group_beats != prepared.group_beats ? &fpga_early_stats_t::geometry :
                                   &fpga_early_stats_t::other, 1);
                };
                const bool stage_act = pipeline_prepared && !prepared.act_staged && !prepared.act_bank_reused &&
                                       !prepared.early_loaded;

                // Consumed B is finalized; C may pack into A's old input slot
                // while A drains to disjoint SPU output. Keep C metadata in lookahead.
                const bool admission_attempted_early = !weight_prefetch && pipeline_prepared && running != nullptr;
                if (admission_attempted_early && !admit_next_tile(prepared)) {
                    fpga_p2_dma_pipeline_invalidate(&lookahead);
                    return false;
                }

                if (running) {
                    p2_cycle_mark(P2CP_PRE, &cp_last);
                    // An early load already took this result and released the job.
                    if (!running->hardware_released) {
                        if (!fpga_wait_and_drain_q8_tile_job(*running, totals, tensor_name, layer_id, k, n, m, 0)) {
                            return false;
                        }
                        p2_cycle_mark(P2CP_DRAIN, &cp_last);
                        if (overlap_results) {
                            if (!fpga_release_pl_scaled_q8_tile_job(*running, true)) {
                                return false;
                            }
                        } else {
                            if (!fpga_accumulate_pl_scaled_q8_tile_job(*running, accum, totals)) {
                                return false;
                            }
                        }
                        p2_cycle_mark(P2CP_RELEASE, &cp_last);
                    }
                    if (totals && running->event_launch_us > 0 && running->event_spu_finality_us > 0 &&
                        prepared.event_prep_begin_us > 0 && prepared.event_prep_done_us > 0) {
                        const long long overlap_begin = std::max(prepared.event_prep_begin_us, running->event_launch_us);
                        const long long overlap_end = std::min(prepared.event_prep_done_us, running->event_spu_finality_us);
                        if (overlap_end > overlap_begin) {
                            totals->scheduler_prepare_overlap_us += overlap_end - overlap_begin;
                        }
                        if (prepared.event_prep_done_us > running->event_spu_finality_us) {
                            totals->scheduler_prepare_late_us += prepared.event_prep_done_us - running->event_spu_finality_us;
                            totals->scheduler_prepare_late_jobs++;
                        } else {
                            totals->scheduler_prepare_headroom_us += running->event_spu_finality_us - prepared.event_prep_done_us;
                        }
                    }
                    prepared.handoff_prev_output_ready_us = running->event_spu_finality_us;
                    prepared.handoff_prev_retire_us = running->event_retire_us;
                    if (stage_act && !fpga_p2_dma_pipeline_prepare_activation(prepared, totals)) {
                        return false;
                    }
                    if (!weight_prefetch && !admission_attempted_early && !admit_next_tile(prepared)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    p2_cycle_mark(P2CP_ACT, &cp_last);
                    // An early-loaded tile was started at the end of its own load.
                    if (!prepared.early_loaded && !fpga_submit_q8_tile_job(prepared, totals)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    count_started_tile();
                    p2_cycle_mark(P2CP_SUBMIT, &cp_last);
                    if (weight_prefetch) {
                        fpga_p2_prefetch_read_ctx_t read_ctx = { running, &accum, totals, false, true };
                        attach_host_work(read_ctx);
                        if (!lookahead.valid && !(ready.valid && !ready.consumed)) {
                            if (!admit_next_tile(prepared)) { fpga_p2_dma_pipeline_invalidate(&lookahead); return false; }
                            if (lookahead.valid) ++g_p2_weight_prefetch_restarts;
                        }
                        if (lookahead.valid && !fpga_p2_weight_prefetch_promote(lookahead, ready)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead); return false;
                        }
                        const bool have_ready = ready.valid && !ready.consumed;
                        p2_cycle_mark(P2CP_ADMIT, &cp_last);
                        if (have_ready && !load_next(read_ctx)) { fpga_p2_dma_pipeline_invalidate(&lookahead); return false; }
                        // Whatever the DMA wait did not cover runs here, in the same order.
                        if (read_ctx.host_step == P2HW_ADMIT && !fpga_p2_prefetch_host_step(read_ctx)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead);
                            return false;
                        }
                        p2_cycle_mark(P2CP_PREFETCH, &cp_last);
                        if (early_on && g_next_src0 && !read_ctx.started && row0 + rows >= n && ib0 + group_blocks >= nb) {
                            unread = running;  // last tile: the next matmul's load can hide this read
                        } else if (!fpga_p2_prefetch_read_complete(read_ctx)) {
                            return false;
                        }
                        p2_cycle_mark(P2CP_TAIL, &cp_last);
                        if (totals && !unread) {
                            ++totals->result_overlap_jobs;
                            totals->result_overlap_host_us += running->host_result_us;
                        }
                        if (cp_top) { g_p2_cycle_us[P2CP_TOTAL] += now_us() - cp_top; ++g_p2_cycle_count; }
                    } else {
                        if (overlap_results) {
                            // No MMIO writes for A after B starts; no B result DMA
                            // before this read completes. Preserve accumulation order.
                            if (!fpga_accumulate_pl_scaled_q8_tile_job(*running, accum, totals, false)) {
                                return false;
                            }
                            if (totals) {
                                ++totals->result_overlap_jobs;
                                totals->result_overlap_host_us += running->host_result_us;
                            }
                        }
                        // Finalize the next tile only after A is accumulated.
                        if (lookahead.valid && !fpga_p2_dma_pipeline_finalize(lookahead)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead);
                            return false;
                        }
                    }
                    running = &prepared;
                } else {
                    if (stage_act && !fpga_p2_dma_pipeline_prepare_activation(prepared, totals)) {
                        return false;
                    }
                    if (!admit_next_tile(prepared)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    if (!fpga_submit_q8_tile_job(prepared, totals)) {
                        fpga_p2_dma_pipeline_invalidate(&lookahead);
                        return false;
                    }
                    count_started_tile();
                    if (weight_prefetch) {
                        fpga_p2_prefetch_read_ctx_t read_ctx = { nullptr, &accum, totals, false, true };
                        attach_host_work(read_ctx);
                        if (!lookahead.valid && !(ready.valid && !ready.consumed)) {
                            if (!admit_next_tile(prepared)) { fpga_p2_dma_pipeline_invalidate(&lookahead); return false; }
                            if (lookahead.valid) ++g_p2_weight_prefetch_restarts;
                        }
                        if (lookahead.valid && !fpga_p2_weight_prefetch_promote(lookahead, ready)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead); return false;
                        }
                        const bool have_ready = ready.valid && !ready.consumed;
                        if (have_ready && !load_next(read_ctx)) { fpga_p2_dma_pipeline_invalidate(&lookahead); return false; }
                        // Whatever the DMA wait did not cover runs here, in the same order.
                        if (read_ctx.host_step == P2HW_ADMIT && !fpga_p2_prefetch_host_step(read_ctx)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead);
                            return false;
                        }
                    } else {
                        if (lookahead.valid && !fpga_p2_dma_pipeline_finalize(lookahead)) {
                            fpga_p2_dma_pipeline_invalidate(&lookahead);
                            return false;
                        }
                    }
                    running = &prepared;
                }

                // Submit has completed all required DMA and launched this job.
                // A failed drain/submit returns before publishing validity.
                weight_bank_loaded[bank] = true;
                act_bank_valid[bank] = reuse_act;
                if (!reuse_act) p3_scratch_valid[bank] = false;
                if (prepared.act_held) {
                    ++g_act_held_jobs;
                } else if (prepared.act_bank_reused) {
                    ++g_p2_act_bank_reused_jobs;
                    g_p2_act_bank_avoided_bytes += prepared.act_bytes;
                }
                if (prepared.weight_bank_reused) {
                    ++reused_jobs;
                    avoided_weight_bytes += prepared.weight_bytes;
                }
                tile_id++;
            }

            ib0 += group_blocks;
        }

        const int64_t next_row0 = row0 + rows;
        if (running && next_row0 < n && can_carry_to_row) {
            continue;
        }
        if (weight_prefetch && ((ready.valid && !ready.consumed) || lookahead.valid)) {
            LOGE("P2 WEIGHT prefetch record left at row flush row0=%lld", (long long) row0);
            fpga_p2_dma_pipeline_invalidate(&lookahead);
            return false;
        }
        if (running) {
            fpga_tile_job_t next  = {};
            const int       state = early_on ? fpga_next_load_prepare(next, *running) : 0;
            if (state < 0) {
                return false;
            }
            if (state > 0) {
                if (!fpga_next_load_dma(next, *running, unread, accum, totals, tensor_name, layer_id, k, n, m)) {
                    return false;
                }
            } else {
                if (unread) {
                    ++g_p2_weight_prefetch_late_reads;
                    if (!fpga_accumulate_pl_scaled_q8_tile_job(*unread, accum, totals, false)) {
                        return false;
                    }
                }
                if (!fpga_wait_and_drain_q8_tile_job(*running, totals, tensor_name, layer_id, k, n, m, 0) ||
                    !fpga_accumulate_pl_scaled_q8_tile_job(*running, accum, totals)) {
                    return false;
                }
            }
            if (unread && totals) {
                ++totals->result_overlap_jobs;
                totals->result_overlap_host_us += unread->host_result_us;
            }
            running = unread = nullptr;
        }

        if (!decode_dst) {
            const long long store0 = now_us();
            for (int64_t col = 0; col < m; ++col) {
                const float * accum_col = &accum[(size_t) (col * rows)];
                for (int row = 0; row < rows; ++row) {
                    store_dst_value(dst, row0 + row, col, accum_col[(size_t) row]);
                }
            }
            if (totals) {
                totals->host_accum_us += now_us() - store0;
            }
        }
    }
    if (g_p3_matmul_active) {
        const uint32_t delta = vpu_rd32(REG_P3_REJECT_COUNT) - p3_reject_before;
        if (totals) totals->p3_reject_delta += delta;
        if (delta != 0U) fpga_fatal("P3 reject count changed");
    }
    if (m > 1) {
        fpga_log_prompt_weight_reuse(tensor_name, m, reused_jobs, avoided_weight_bytes);
    }
    return true;
}

static bool fpga_hw_q8_0_matmul_dma_to_ip(const struct ggml_tensor * src0,
                                          const struct ggml_tensor * src1,
                                          const struct ggml_tensor * dst,
                                          fpga_stage_totals_t *      totals,
                                          const char *               tensor_name,
                                          int                        layer_id) {
    const int64_t k  = src0->ne[0];
    const int64_t n  = src0->ne[1];
    const int64_t m  = src1->ne[1];
    const int64_t nb = k / VPU_QK8_0;

    std::vector<block_q8_0_t> & act_blocks_all = g_scratch.act_blocks_all;
    std::vector<float> &        accum          = g_scratch.accum;

    // P2 production requires ping-pong.
    const bool use_pl_scale_path = g_spu_q8_scale_stream_supported;

    const long long quant0 = now_us();
    if (g_act_held) {
        act_blocks_all.resize((size_t) nb);  // the tiles need valid pointers; nothing reads the blocks
    } else if (!ensure_quantized_activation_matrix(src1, m, k, act_blocks_all, tensor_name, layer_id)) {
        return false;
    }
    if (totals) {
        totals->prep_us += now_us() - quant0;
    }

    if (use_pl_scale_path) {
        // Decode (m == 1) uses P3 split scale; prompt columns keep the P2 scale stream.
        const uint32_t want_mode = m == 1 ? 1U : 0U;
        const long long mode_switches_before = g_p3_mode_switches;
        if (!fpga_enforce_p2_stream_mode("P2 dispatch route", nullptr, want_mode)) {
            return false;
        }
        g_p3_matmul_active = want_mode == 1U;
        if (totals) totals->p3_mode_switches += g_p3_mode_switches - mode_switches_before;
        if (!g_pingpong_scheduler_enabled) {
            LOGE("ordinary P2 requires admitted ping-pong scheduling; no serialized fallback");
            return false;
        }
        return fpga_hw_q8_0_matmul_dma_to_ip_pipelined(src0, dst, act_blocks_all, totals, tensor_name,
                                                       layer_id, k, n, m, nb, accum);
    }

    LOGE("P2 scale stream is unavailable; refusing raw execution");
    return false;
}

// ===== 12. Public API =====

// Exact byte interval the hook will write in dst; checked before launch so a bad stride
// or an output aliasing a live input is rejected instead of corrupting the heap.
static bool fpga_tensor_access_range(const struct ggml_tensor *   tensor,
                                     int64_t                      dim0,
                                     int64_t                      dim1,
                                     size_t                       element_bytes,
                                     fpga_tensor_access_range_t * range) {
    if (!tensor || !tensor->data || dim0 <= 0 || dim1 <= 0) {
        return false;
    }
    if ((uint64_t) dim0 > (uint64_t) std::numeric_limits<size_t>::max() ||
        (uint64_t) dim1 > (uint64_t) std::numeric_limits<size_t>::max()) {
        return false;
    }

    size_t dim0_offset    = 0U;
    size_t dim1_offset    = 0U;
    size_t last_offset    = 0U;
    size_t required_bytes = 0U;
    if (!checked_size_mul((size_t) (dim0 - 1), tensor->nb[0], &dim0_offset) ||
        !checked_size_mul((size_t) (dim1 - 1), tensor->nb[1], &dim1_offset) ||
        !checked_size_add(dim0_offset, dim1_offset, &last_offset) ||
        !checked_size_add(last_offset, element_bytes, &required_bytes)) {
        return false;
    }

    const uintptr_t begin = (uintptr_t) tensor->data;
    if (begin > std::numeric_limits<uintptr_t>::max() - required_bytes) {
        return false;
    }
    if (range) {
        range->begin = begin;
        range->end   = begin + required_bytes;
        range->bytes = required_bytes;
    }
    return true;
}

static bool fpga_tensor_ranges_overlap(const fpga_tensor_access_range_t & lhs, const fpga_tensor_access_range_t & rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

static bool fpga_validate_tensors(const struct ggml_tensor * src0,
                                  const struct ggml_tensor * src1,
                                  const struct ggml_tensor * dst,
                                  bool                       require_packed_q8_capability,
                                  const char **              reason) {
    if (!src0 || !src1 || !dst) {
        *reason = "unsupported DMA-to-IP tiling case: null tensor";
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        *reason = "unsupported DMA-to-IP tiling case: requires Q8_0 x F32 -> F32";
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    if (k <= 0 || n <= 0 || m <= 0) {
        *reason = "unsupported DMA-to-IP tiling case: empty tensor";
        return false;
    }
    if (k != src1->ne[0] || n != dst->ne[0] || m != dst->ne[1]) {
        *reason = "unsupported DMA-to-IP tiling case: shape mismatch";
        return false;
    }
    if (k % VPU_QK8_0 != 0) {
        *reason = "unsupported DMA-to-IP tiling case: K is not divisible by 32";
        return false;
    }
    if ((uint64_t) k > (uint64_t) std::numeric_limits<size_t>::max() ||
        (uint64_t) n > (uint64_t) std::numeric_limits<size_t>::max() ||
        (uint64_t) m > (uint64_t) std::numeric_limits<size_t>::max()) {
        *reason = "unsupported DMA-to-IP tiling case: tensor dimensions exceed host size arithmetic";
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 ||
        dst->ne[3] != 1) {
        *reason = "unsupported DMA-to-IP tiling case: batched tensor dimensions";
        return false;
    }
    if (src1->nb[0] != (int64_t) sizeof(float) || dst->nb[0] != (int64_t) sizeof(float)) {
        *reason = "unsupported DMA-to-IP tiling case: non-F32 row stride";
        return false;
    }
    size_t src0_row_bytes         = 0U;
    size_t src1_row_bytes         = 0U;
    size_t dst_row_bytes          = 0U;
    size_t activation_block_count = 0U;
    if (!checked_size_mul((size_t) (k / VPU_QK8_0), sizeof(block_q8_0_t), &src0_row_bytes) ||
        !checked_size_mul((size_t) k, sizeof(float), &src1_row_bytes) ||
        !checked_size_mul((size_t) n, sizeof(float), &dst_row_bytes) ||
        !checked_size_mul((size_t) m, (size_t) (k / VPU_QK8_0), &activation_block_count)) {
        *reason = "unsupported DMA-to-IP tiling case: tensor layout size overflows host allocation arithmetic";
        return false;
    }
    (void) activation_block_count;
    if (src0->nb[0] != sizeof(block_q8_0_t) || src0->nb[1] < src0_row_bytes || src1->nb[1] < src1_row_bytes ||
        dst->nb[1] < dst_row_bytes) {
        *reason = "unsupported DMA-to-IP tiling case: tensor stride is smaller than its logical row";
        return false;
    }
    if ((src0->nb[1] % alignof(block_q8_0_t)) != 0U || (src1->nb[1] % alignof(float)) != 0U ||
        (dst->nb[1] % alignof(float)) != 0U || ((uintptr_t) src0->data % alignof(block_q8_0_t)) != 0U ||
        ((uintptr_t) src1->data % alignof(float)) != 0U || ((uintptr_t) dst->data % alignof(float)) != 0U) {
        *reason = "unsupported DMA-to-IP tiling case: typed Q8/F32 data or padded row stride is misaligned";
        return false;
    }
    fpga_tensor_access_range_t src0_range = {};
    fpga_tensor_access_range_t src1_range = {};
    fpga_tensor_access_range_t dst_range  = {};
    if (!fpga_tensor_access_range(src0, k / VPU_QK8_0, n, sizeof(block_q8_0_t), &src0_range) ||
        !fpga_tensor_access_range(src1, k, m, sizeof(float), &src1_range) ||
        !fpga_tensor_access_range(dst, n, m, sizeof(float), &dst_range) || src0_range.bytes > ggml_nbytes(src0) ||
        src1_range.bytes > ggml_nbytes(src1) || dst_range.bytes > ggml_nbytes(dst)) {
        *reason = "unsupported DMA-to-IP tiling case: tensor byte span does not cover host read/write layout";
        return false;
    }

    if (fpga_tensor_ranges_overlap(src0_range, dst_range)) {
        *reason = "unsupported DMA-to-IP tiling case: destination aliases immutable weight storage";
        return false;
    }
    if (fpga_tensor_ranges_overlap(src1_range, dst_range)) {
        // Q/K/V share this input; writing dst over it would corrupt the later K/V matmuls.
        *reason = "unsupported DMA-to-IP tiling case: destination aliases live F32 activation storage";
        return false;
    }
    if (require_packed_q8_capability && !g_packed_q8_supported) {
        *reason = "unsupported DMA-to-IP tiling case: packed Q8 capability unavailable";
        return false;
    }
    return true;
}

#if defined(__aarch64__)
// Init-only probe of the Device-mapped WEIGHT staging slot 0. Runs before any DMA job or helper
// exists; every job rewrites its full payload before the slot is read by ZDMA.
// kind: 0 stp x, 1 stp q, 2 st1 x4, 3 ldp x, 4 ldp q, 5 ld1 x4. Returns the best of 4 reps in GB/s.
static double fpga_mem_probe_gbps(volatile uint8_t * region, size_t bytes, int kind) {
    alignas(64) static const uint8_t src[64] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    long long best_us = LLONG_MAX;
    for (int rep = 0; rep < 4; ++rep) {
        const long long t0 = monotonic_now_us();
        for (size_t off = 0; off < bytes; off += 64U) {
            volatile uint8_t * p = region + off;
            switch (kind) {
                case 0:
                    __asm__ __volatile__("ldp x9, x10, [%1]\n\t"
                                         "stp x9, x10, [%0]\n\tstp x9, x10, [%0, #16]\n\t"
                                         "stp x9, x10, [%0, #32]\n\tstp x9, x10, [%0, #48]"
                                         : : "r"(p), "r"(src) : "x9", "x10", "memory");
                    break;
                case 1:
                    __asm__ __volatile__("ldp q16, q17, [%1]\n\t"
                                         "stp q16, q17, [%0]\n\tstp q16, q17, [%0, #32]"
                                         : : "r"(p), "r"(src) : "v16", "v17", "memory");
                    break;
                case 2:
                    __asm__ __volatile__("ld1 {v16.2d, v17.2d, v18.2d, v19.2d}, [%1]\n\t"
                                         "st1 {v16.2d, v17.2d, v18.2d, v19.2d}, [%0]"
                                         : : "r"(p), "r"(src) : "v16", "v17", "v18", "v19", "memory");
                    break;
                case 3:
                    __asm__ __volatile__("ldp x9, x10, [%0]\n\tldp x9, x10, [%0, #16]\n\t"
                                         "ldp x9, x10, [%0, #32]\n\tldp x9, x10, [%0, #48]"
                                         : : "r"(p) : "x9", "x10", "memory");
                    break;
                case 4:
                    __asm__ __volatile__("ldp q16, q17, [%0]\n\tldp q16, q17, [%0, #32]"
                                         : : "r"(p) : "v16", "v17", "memory");
                    break;
                default:
                    __asm__ __volatile__("ld1 {v16.2d, v17.2d, v18.2d, v19.2d}, [%0]"
                                         : : "r"(p) : "v16", "v17", "v18", "v19", "memory");
                    break;
            }
        }
        mmio_fence();
        const long long us = monotonic_now_us() - t0;
        if (us > 0 && us < best_us) best_us = us;
    }
    return best_us == LLONG_MAX ? 0.0 : (double) bytes / (double) best_us / 1000.0;
}
#endif

static constexpr int      FPGA_BW_DUAL_REPS       = 512;         // per channel, about 28 ms at 4.8 GB/s

// Runs FPGA_BW_DUAL_REPS transfers on each channel at once. Returns the summed GB/s, or 0 on failure.
// On return every channel is idle and back in normal mode.
static double fpga_bw_run(const fpga_bw_channel_t * ch, int count, uint32_t bytes, uint32_t ctrl0,
                          double * per_ch_gbps = nullptr) {
    int       left[2] = { FPGA_BW_DUAL_REPS, FPGA_BW_DUAL_REPS };
    long long t_end[2] = { 0, 0 };
    bool      ok      = true;
    for (int i = 0; i < count; ++i) {
        ch[i].regs->ZDMA_CH_CTRL0 = ctrl0;
    }
    mmio_fence();
    const long long t0 = monotonic_now_us();
    for (int i = 0; i < count && ok; ++i) {
        ok = fpga_bw_launch(ch[i], bytes);
    }
    for (int active = count; ok && active > 0;) {
        for (int i = 0; i < count && ok; ++i) {
            if (left[i] == 0) {
                continue;
            }
            const uint32_t ctrl2 = ch[i].regs->ZDMA_CH_CTRL2;
            const uint32_t isr   = ch[i].regs->ZDMA_CH_ISR;
            if ((isr & ZDMA_ISR_ERROR_MASK) != 0U || monotonic_now_us() - t0 > g_dma_timeout_us) {
                LOGE("BW_DUAL channel=%d isr=0x%08x ctrl2=0x%08x left=%d", ch[i].regs == g_dma ? 0 : 1, isr, ctrl2,
                     left[i]);
                ok = false;
            } else if ((isr & ZDMA_ISR_DMA_DONE) != 0U && (ctrl2 & ZDMA_CTRL2_EN) == 0U) {
                if (--left[i] == 0) {
                    t_end[i] = monotonic_now_us();
                    --active;
                } else {
                    ok = fpga_bw_launch(ch[i], bytes);
                }
            }
        }
    }
    const long long us = monotonic_now_us() - t0;
    // There is no safe ZDMA abort: a channel that stays enabled still owns the staging slots.
    const long long drain = monotonic_now_us();
    for (int i = 0; i < count; ++i) {
        while ((ch[i].regs->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
            if (monotonic_now_us() - drain > g_dma_timeout_us) {
                fpga_fatal("BW_DUAL: ZDMA EN remained set; refusing to reuse the staging slots");
            }
        }
        ch[i].regs->ZDMA_CH_CTRL0 = FPGA_BW_CTRL0_NORMAL;
        mmio_fence();
        if (ch[i].regs->ZDMA_CH_CTRL0 != FPGA_BW_CTRL0_NORMAL) {
            fpga_fatal("BW_DUAL: ZDMA CTRL0 did not return to normal mode");
        }
    }
    if (per_ch_gbps) {
        for (int i = 0; i < count; ++i) {
            const long long ch_us = t_end[i] - t0;
            per_ch_gbps[i] = ok && ch_us > 0 ? (double) bytes * FPGA_BW_DUAL_REPS / (double) ch_us / 1000.0 : 0.0;
        }
    }
    return ok && us > 0 ? (double) bytes * FPGA_BW_DUAL_REPS * count / (double) us / 1000.0 : 0.0;
}

// WEIGHT-port runs of the probe, in GB/s; printed as BW_WEIGHT_PORTS.
struct fpga_bw_ports_t {
    double       w = 0.0, wc = 0.0, wc_w = 0.0, wc_c = 0.0;
    const char * wc_copy = "not_run";
    double       p1 = 0.0, p2 = 0.0, p12 = 0.0, p12_p1 = 0.0, p12_p2 = 0.0;
};

// Four disjoint 256 KiB quarters of the two WEIGHT staging slots: src0, src1, dst0, dst1.
static const char * fpga_bw_measure_dual(volatile dma_ctrl * dma1, fpga_bw_dual_t * out, fpga_bw_ports_t * ports) {
    const uint32_t bytes = P2_PIPELINE_WEIGHT_SLOT_BYTES / 2U;
    static_assert(P2_PIPELINE_WEIGHT_SLOT_BYTES / 2U <= FPGA_DEFAULT_ZDMA_MAX_TRANSFER_BYTES,
                  "dual probe transfer exceeds the per-descriptor ZDMA cap");
    const uint64_t          src   = DDR_BASE_PHYS + WEIGHT_BASE;
    const uint64_t          dst   = src + P2_PIPELINE_WEIGHT_SLOT_BYTES;
    const fpga_bw_channel_t ch[2] = { { g_dma, src, dst }, { dma1, src + bytes, dst + bytes } };
    volatile uint64_t *     mem   = reinterpret_cast<volatile uint64_t *>(
        ddr_ptr(WEIGHT_BASE, (size_t) P2_PIPELINE_WEIGHT_SLOT_BYTES * P2_PIPELINE_WEIGHT_SLOT_COUNT));
    const size_t words = P2_PIPELINE_WEIGHT_SLOT_BYTES / sizeof(uint64_t);
    for (size_t i = 0; i < words; ++i) {
        mem[i]         = (i + 1U) * 0x9E3779B97F4A7C15ULL;
        mem[words + i] = 0U;
    }
    mmio_fence();

    for (int c = 0; c < 2; ++c) {
        out->read_gbps[c] = fpga_bw_run(&ch[c], 1, bytes, FPGA_BW_CTRL0_READ_ONLY);
    }
    const bool apm      = fpga_bw_probe_begin();
    out->read_gbps[2]   = fpga_bw_run(ch, 2, bytes, FPGA_BW_CTRL0_READ_ONLY);
    out->ddr_read_bytes = apm ? fpga_bw_probe_end() : 0.0;
    out->expected_bytes = 2.0 * FPGA_BW_DUAL_REPS * bytes;
    for (int c = 0; c < 2; ++c) {
        out->copy_gbps[c] = fpga_bw_run(&ch[c], 1, bytes, FPGA_BW_CTRL0_NORMAL);
    }
    for (size_t i = 0; i < words; ++i) {
        mem[words + i] = 0U;
    }
    mmio_fence();
    out->copy_gbps[2] = fpga_bw_run(ch, 2, bytes, FPGA_BW_CTRL0_NORMAL);
    mmio_fence();
    for (int i = 0; i < 3; ++i) {
        if (out->read_gbps[i] <= 0.0 || out->copy_gbps[i] <= 0.0) {
            return "transfer_failed";
        }
    }
    for (size_t i = 0; i < words; ++i) {
        if (mem[words + i] != (i + 1U) * 0x9E3779B97F4A7C15ULL) {
            return "copied_data_mismatch";
        }
    }

    // WEIGHT port runs: channel 0 into the IP, alone and next to a channel-1 DDR copy.
    configure_vpu(VPU_DEFAULT_ROWS, VPU_DEFAULT_BEATS, VPU_MODE_PACKED_Q8);
    vpu_select_banks(0, 0);
    const fpga_bw_channel_t w_ch[2] = { { g_dma, src, LMM_BASE_PHYS + (uint64_t) WEIGHT_BASE }, ch[1] };
    double                  per[2]  = {};
    ports->w = fpga_bw_run(&w_ch[0], 1, bytes, FPGA_BW_CTRL0_NORMAL);
    const size_t half = words / 2U;
    for (size_t i = 0; i < half; ++i) {
        mem[words + half + i] = 0U;
    }
    mmio_fence();
    ports->wc   = fpga_bw_run(w_ch, 2, bytes, FPGA_BW_CTRL0_NORMAL, per);
    ports->wc_w = per[0];
    ports->wc_c = per[1];
    mmio_fence();
    ports->wc_copy = "ok";
    for (size_t i = 0; i < half; ++i) {
        if (mem[words + half + i] != (half + i + 1U) * 0x9E3779B97F4A7C15ULL) {
            ports->wc_copy = "mismatch";
            break;
        }
    }
    if (g_dual_weight_enabled) {
        const fpga_bw_channel_t p_ch[2] = { { g_dma, src, LMM_BASE_PHYS + (uint64_t) WEIGHT_EVEN_IP_OFF },
                                            { dma1, src + bytes, DUAL_P2_ODD_PHYS } };
        ports->p1     = fpga_bw_run(&p_ch[0], 1, bytes, FPGA_BW_CTRL0_NORMAL);
        ports->p2     = fpga_bw_run(&p_ch[1], 1, bytes, FPGA_BW_CTRL0_NORMAL);
        ports->p12    = fpga_bw_run(p_ch, 2, bytes, FPGA_BW_CTRL0_NORMAL, per);
        ports->p12_p1 = per[0];
        ports->p12_p2 = per[1];
    }
    return nullptr;
}

static void fpga_bandwidth_dual_probe(void) {
    // The dual weight port already owns channel 1: reuse it and leave it open.
    const bool          shared = g_dma1 != nullptr;
    volatile dma_ctrl * dma1   = shared ? g_dma1 : nullptr;
    int                 fd     = -1;
    fpga_bw_dual_t      result = {};
    fpga_bw_ports_t     ports  = {};
    result.note = shared ? nullptr : fpga_bw_open_dma1(&dma1, &fd);
    if (!result.note) {
        if (!zdma_wait_channel_disabled("BW_DUAL", "before_probe")) {
            fpga_fatal("BW_DUAL: channel 0 is not idle");
        }
        fpga_bw_init_dma1(dma1);
        result.note = fpga_bw_measure_dual(dma1, &result, &ports);
        dma1->ZDMA_CH_ISR = ZDMA_ISR_CLEAR_ALL;
        mmio_fence();
    }
    if (!shared && dma1) {
        munmap(const_cast<dma_ctrl *>(dma1), DMA_MMAP_SIZE);
    }
    if (!shared && fd >= 0) {
        close(fd);
    }
    fpga_bw_set_dual_probe(result);
    fpga_log_line(true, "BW_WEIGHT_PORTS", true,
                  "w=%.2f c=%.2f wc=%.2f wc_w=%.2f wc_c=%.2f wc_copy=%s dual=%d p1=%.2f p2=%.2f p12=%.2f "
                  "p12_p1=%.2f p12_p2=%.2f",
                  ports.w, result.copy_gbps[1], ports.wc, ports.wc_w, ports.wc_c, ports.wc_copy,
                  g_dual_weight_enabled ? 1 : 0, ports.p1, ports.p2, ports.p12, ports.p12_p1, ports.p12_p2);
}

// FPGA_BW_REPORT only: copies WEIGHT staging slot 0 to slot 1 to time ZDMA without the IP port.
// Runs before any job; every job rewrites its full payload before a slot is read again.
static void fpga_bandwidth_start(void) {
    if (!fpga_bw_enabled()) {
        return;
    }
    std::string apm_dev, apm_name;
    size_t      apm_bytes = 0;
    const bool  apm_found = find_uio_device_by_addr(0xFD0B0000ULL, "axi-pmon", &apm_dev, &apm_bytes, &apm_name);
    fpga_bw_start(apm_found ? apm_dev.c_str() : nullptr, apm_bytes, g_dual_weight_enabled ? 2 : 1);

    static constexpr int REPS  = 64;
    const size_t         bytes = std::min<size_t>(g_zdma_max_transfer_bytes, P2_PIPELINE_WEIGHT_SLOT_BYTES);
    const uint64_t       src   = DDR_BASE_PHYS + WEIGHT_BASE;
    const uint64_t       dst   = src + P2_PIPELINE_WEIGHT_SLOT_BYTES;
    const long long      t0    = monotonic_now_us();
    for (int rep = 0; rep < REPS; ++rep) {
        if (!fpga_dma_copy_one(src, dst, bytes, "BW_PROBE")) {
            fpga_fatal("bandwidth probe: ZDMA DDR-to-DDR copy failed");
        }
    }
    const long long us = monotonic_now_us() - t0;
    fpga_bw_set_dma_probe(us > 0 ? (double) bytes * REPS / (double) us / 1000.0 : 0.0);
    fpga_bandwidth_dual_probe();
}

// FPD_SLCR AFI_FS: data width of HPM0 (bits [9:8]) and HPM1 (bits [11:10]); never kept mapped.
static constexpr uint64_t FPD_SLCR_AFI_FS_PHYS = 0x00000000FD615000ULL;

static bool fpga_read_afi_fs(uint32_t * value) {
    *value       = 0U;
    const int fd = open("/dev/mem", O_RDONLY | O_SYNC | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    void * map = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, (off_t) FPD_SLCR_AFI_FS_PHYS);
    if (map == MAP_FAILED) {
        close(fd);
        return false;
    }
    *value = *static_cast<volatile uint32_t *>(map);
    munmap(map, 4096);
    close(fd);
    return true;
}

// Read-only 32-bit read of one physical register through /dev/mem: maps the 4 KiB page that holds it.
static bool fpga_read_phys32(uint64_t phys, uint32_t * value) {
    *value = 0U;
    if ((phys & 3ULL) != 0U) {
        return false;
    }
    const int fd = open("/dev/mem", O_RDONLY | O_SYNC | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    void * map = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, (off_t) (phys & ~0xFFFULL));
    if (map == MAP_FAILED) {
        close(fd);
        return false;
    }
    *value = *reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(map) + (size_t) (phys & 0xFFFULL));
    munmap(map, 4096);
    close(fd);
    return true;
}

// Loading a .bit does not set the PS side of the AXI ports. When a port is not 128 bits wide, sets the masked field of
// its PS register and reads it back. An unreadable register is left to the later checks; a refused write is fatal.
static void fpga_ps_set_port_width(const char * port, uint64_t phys, uint32_t mask, uint32_t want) {
    uint32_t before = 0U;
    if (!fpga_read_phys32(phys, &before)) {
        fpga_log_line(true, "PS_PORT_WIDTH", true, "port=%s reg=0x%08llx action=unreadable", port,
                      (unsigned long long) phys);
        return;
    }
    if ((before & mask) == want) {
        fpga_log_line(true, "PS_PORT_WIDTH", true, "port=%s reg=0x%08llx value=0x%08x action=none", port,
                      (unsigned long long) phys, before);
        return;
    }
    // Logged before the write, so the log names the register if the write itself kills the process.
    fpga_log_line(true, "PS_PORT_WIDTH", true, "port=%s reg=0x%08llx value=0x%08x action=write", port,
                  (unsigned long long) phys, before);
    const int fd = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
    if (fd < 0) {
        fpga_fatal("PS port %s is not 128 bits wide (reg=0x%08llx value=0x%08x) and /dev/mem cannot be opened for writing",
                   port, (unsigned long long) phys, before);
    }
    void * map = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) (phys & ~0xFFFULL));
    if (map == MAP_FAILED) {
        close(fd);
        fpga_fatal("PS port %s is not 128 bits wide (reg=0x%08llx value=0x%08x) and its register cannot be mapped for writing",
                   port, (unsigned long long) phys, before);
    }
    volatile uint32_t * const reg =
        reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(map) + (size_t) (phys & 0xFFFULL));
    mmio_fence();
    *reg = (before & ~mask) | want;
    mmio_fence();
    const uint32_t after = *reg;
    munmap(map, 4096);
    close(fd);
    if ((after & mask) != want) {
        fpga_fatal("PS port %s stays at the wrong width after the write: reg=0x%08llx before=0x%08x after=0x%08x", port,
                   (unsigned long long) phys, before, after);
    }
    fpga_log_line(true, "PS_PORT_WIDTH", true, "port=%s reg=0x%08llx value=0x%08x action=done", port,
                  (unsigned long long) phys, after);
}

// HPM0 and HPM1, before the first access to the PL: at 32 bits only registers on a 16-byte boundary read back right.
static void fpga_ps_set_hpm_width(void) {
    fpga_ps_set_port_width("HPM0_HPM1", FPD_SLCR_AFI_FS_PHYS, 0x00000F00U, 0x00000A00U);
}

static void fpga_dual_weight_read_counters(uint32_t (&out)[4]) {
    out[0] = vpu_rd32(REG_DUAL_P1_EVEN_BEATS);
    out[1] = vpu_rd32(REG_DUAL_P2_BEATS);
    out[2] = vpu_rd32(REG_DUAL_P2_REJECTS);
    out[3] = vpu_rd32(REG_DUAL_COLLISIONS);
}

static void fpga_dual_weight_close_dma1(void) {
    if (g_dma1) {
        munmap(const_cast<dma_ctrl *>(g_dma1), DMA_MMAP_SIZE);
    }
    if (g_dma1_fd >= 0) {
        close(g_dma1_fd);
    }
    g_dma1    = nullptr;
    g_dma1_fd = -1;
}

// Runs the dual-port start-up checks. Returns "ok" or the reason; delta[] is set once the counters were read.
static const char * fpga_dual_weight_init_run(uint32_t spu_caps, uint32_t * afi_fs, uint32_t (&delta)[4]) {
    const char * env = getenv("FPGA_DUAL_WEIGHT");
    if (env && strcmp(env, "0") == 0) {
        return "disabled_by_env";
    }
    if (env && strcmp(env, "1") != 0) {
        fpga_fatal("FPGA_DUAL_WEIGHT must be unset, 0 or 1 (got \"%s\")", env);
    }
    if ((spu_caps & SPU_CAP_DUAL_WEIGHT_PORT) == 0U) {
        return "cap_missing";
    }
    if (!g_zdma_chain_enabled) {
        return "chain_disabled";
    }
    if (!fpga_read_afi_fs(afi_fs)) {
        return "afi_fs_unreadable";
    }
    if (((*afi_fs >> 10U) & 3U) != 2U) {  // DW_SS1_SEL: HPM1 data width, 2 = 128 bit
        return "hpm1_not_128bit";
    }
    const char * open_reason = fpga_bw_open_dma1(&g_dma1, &g_dma1_fd);
    if (open_reason) {
        return open_reason;
    }
    fpga_bw_init_dma1(g_dma1);

    configure_vpu(VPU_DEFAULT_ROWS, VPU_DEFAULT_BEATS, VPU_MODE_PACKED_Q8);
    vpu_select_banks(0, 0);
    uint32_t before[4] = {}, after[4] = {};
    fpga_dual_weight_read_counters(before);

    const uint32_t            bytes = DUAL_WINDOW_BYTES;
    volatile uint32_t * const pat   = ddr_checked_u32_ptr(WEIGHT_BASE, bytes);
    for (uint32_t i = 0U; i < bytes / sizeof(uint32_t); ++i) {
        pat[i] = fpga_dma_chain_test_word(i);
    }
    const uint64_t src = DDR_BASE_PHYS + (uint64_t) WEIGHT_BASE;
    const uint64_t p1  = LMM_BASE_PHYS + (uint64_t) WEIGHT_EVEN_IP_OFF;
    bool           ok  = fpga_p2_ddr_sync(WEIGHT_BASE, bytes, false, "DUAL_SELFTEST");

    // Small write first: 16 beats on each port.
    const fpga_bw_channel_t ch1 = { g_dma1, src, DUAL_P2_ODD_PHYS };
    if (ok) {
        ok = fpga_bw_launch(ch1, 256U) && fpga_dma1_wait("DUAL_SELFTEST", 256U);
    }
    if (ok) {
        ok = fpga_dma_copy(src, p1, 256U, "DUAL_SELFTEST");
    }
    // Full windows, both channels at once.
    if (ok && fpga_bw_launch(ch1, bytes)) {
        const bool ch0_ok = fpga_dma_copy(src, p1, bytes, "DUAL_SELFTEST");
        const bool ch1_ok = fpga_dma1_wait("DUAL_SELFTEST", bytes);
        ok                = ch0_ok && ch1_ok;
    } else {
        ok = false;
    }

    fpga_dual_weight_read_counters(after);
    for (int i = 0; i < 4; ++i) {
        delta[i] = after[i] - before[i];
        g_dual_hw_base[i] = after[i];
    }
    if (!ok) {
        return "transfer_failed";
    }
    static constexpr uint32_t want_beats = (256U + DUAL_WINDOW_BYTES) / 16U;  // 16400
    if (delta[0] != want_beats || delta[1] != want_beats || delta[2] != 0U || delta[3] != 0U) {
        return "counter_mismatch";
    }
    return "ok";
}

// Chooses one or two WEIGHT ports for the whole run, before any pack helper or tile exists.
static void fpga_dual_weight_init(void) {
    g_dual_weight_enabled = false;
    const uint32_t spu_caps  = vpu_rd32(REG_SPU_CAPS);
    uint32_t       afi_fs    = 0U;
    uint32_t       delta[4]  = {};
    const char *   reason    = fpga_dual_weight_init_run(spu_caps, &afi_fs, delta);
    if (strcmp(reason, "ok") == 0) {
        g_dual_weight_enabled = true;
        fpga_q8_pack_set_split_pairs(true);
    } else {
        fpga_dual_weight_close_dma1();
    }
    fpga_log_line(true, "DUAL_WEIGHT_INIT", true,
                  "enabled=%d reason=%s spu_caps=0x%08x afi_fs=0x%08x d_p1_even=%u d_p2=%u d_p2_reject=%u "
                  "d_collision=%u",
                  g_dual_weight_enabled ? 1 : 0, reason, spu_caps, afi_fs, delta[0], delta[1], delta[2], delta[3]);
}

// After the bandwidth probe: the model's counters start here. The probe must not have caused rejects.
static void fpga_dual_weight_capture_base(void) {
    if (!g_dual_weight_enabled) {
        return;
    }
    uint32_t now[4] = {};
    fpga_dual_weight_read_counters(now);
    if (now[2] != g_dual_hw_base[2] || now[3] != g_dual_hw_base[3]) {
        fpga_fatal("dual weight port rejected writes during the bandwidth probe");
    }
    for (int i = 0; i < 4; ++i) {
        g_dual_hw_base[i] = now[i];
    }
}

// TASK P0: read-only board facts for SPU. It needs the VPU map to cover 0x450000 and FPCR.FZ (bit 24) = 0.
// vpu_map_size is the UIO map0 size; vpu_mapped is what this host maps.
static void fpga_env_info_log(void) {
    const std::string dev = g_vpu_map_source.substr(0, g_vpu_map_source.find('('));
    std::string       uio;
    size_t            advertised    = 0;
    char              size_text[32] = "na";
    if (uio_name_from_dev_path(dev, &uio) && parse_uio_map_size(uio, &advertised)) {
        snprintf(size_text, sizeof(size_text), "0x%zx", advertised);
    }
    char fpcr_text[48] = "fpcr=na fz=na";
#if defined(__aarch64__)
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    snprintf(fpcr_text, sizeof(fpcr_text), "fpcr=0x%llx fz=%d", (unsigned long long) fpcr, (int) ((fpcr >> 24) & 1U));
#endif
    fpga_log_line(true, "ENV_INFO", true, "vpu_uio=%s vpu_map_size=%s vpu_mapped=0x%zx %s", dev.c_str(), size_text,
                  g_vpu_map_size, fpcr_text);
}

// TASK P0 (FPGA_SPU_MMIO_BENCH=1): CPU MMIO cost at SPU_IN (0x300000-0x33FFFF), which neither the host
// nor the stream uses. Same 128-bit copy pair as P2 residency (ldp/stp q on aarch64). Init only, before any job.
static void fpga_spu_mmio_bench(void) {
    const char * env = getenv("FPGA_SPU_MMIO_BENCH");
    if (env == nullptr || strcmp(env, "1") != 0) {
        return;
    }
    static constexpr uint32_t SPU_IN_BENCH_BASE = 0x00300000;
    static constexpr uint32_t SPU_IN_BENCH_END  = 0x00340000;
    static constexpr int      REPS              = 200;
    static constexpr size_t   FLOATS[2]         = { 1152U, 6912U };
    const size_t capacity = (size_t) g_spu_word_capacity * 16U;  // SPU local memory words of 16 bytes
    for (const size_t n : FLOATS) {
        const size_t bytes = n * sizeof(float);
        if (bytes > SPU_IN_BENCH_END - SPU_IN_BENCH_BASE || bytes > capacity ||
            (size_t) SPU_IN_BENCH_BASE + bytes > g_vpu_map_size) {
            fpga_log_line(true, "SPU_MMIO_BENCH", true, "bytes=%zu skipped=1 spu_word_capacity=%u vpu_mapped=0x%zx",
                          bytes, g_spu_word_capacity, g_vpu_map_size);
            continue;
        }
        std::vector<uint32_t> pattern(n);
        for (size_t i = 0; i < n; ++i) {
            pattern[i] = ((uint32_t) i * 0x9E3779B1U) ^ 0xA5C35A3CU;
        }
        const uint8_t *    src = reinterpret_cast<const uint8_t *>(pattern.data());
        volatile uint8_t * dst = g_vpu + SPU_IN_BENCH_BASE;
        const long long    t0  = monotonic_now_us();
        for (int rep = 0; rep < REPS; ++rep) {
            fpga_p2_residency_store(dst, src, bytes);
        }
        mmio_fence();
        const long long t1    = monotonic_now_us();
        bool            match = true;
        for (int rep = 0; rep < REPS; ++rep) {
            uint8_t actual = 0;
            if (fpga_p2_residency_mismatch(dst, src, bytes, &actual) != bytes) {
                match = false;
            }
        }
        const long long t2 = monotonic_now_us();
        fpga_log_line(true, "SPU_MMIO_BENCH", true, "bytes=%zu write_us_avg=%.2f read_us_avg=%.2f match=%d", bytes,
                      (double) (t1 - t0) / REPS, (double) (t2 - t1) / REPS, match ? 1 : 0);
    }
}

static bool fpga_node_runs_on_fpga(const struct ggml_tensor * node);

// ===== TASK P1 SPU begin =====
// RMSNorm(+MUL), RoPE NEOX, Softmax and GEGLU on PL SPU in fp32 (RTL contract TASK_exp1 §3).
// Thread 0 runs every call under g_mutex, in RTL §3.5 order: stream gate, data writes, MODE/LEN/AUX,
// CTRL=1, poll, OUT readback, CTRL=2. Every unsupported case is fatal; there is no CPU fallback.
// TASK X: GEGLU_Q8 and RMSNORM_Q8 also keep the result as Q8 in the PL. When every user is an FPGA matmul, OUT is
// not read and those matmuls run with VPU MODE bit 5. The PL holds one result until the next Q8 command.
static constexpr uint32_t SPU_IN_BASE             = 0x00300000;
static constexpr uint32_t SPU_INB_BASE           = 0x00400000;
static constexpr uint32_t SPU_OPS_OUT_BASE           = 0x00410000;
static constexpr uint32_t SPU_ROPE_BASE          = 0x00420000;  // set s at +s * SPU_ROPE_SET_BYTES
static constexpr uint32_t SPU_ROPE_SET_BYTES     = 0x00000400;
static constexpr uint32_t SPU_MASK_BASE          = 0x00421000;
static constexpr uint32_t SPU_GELU_BASE          = 0x00430000;
static constexpr uint32_t REG_SPU_MODE            = 0x000000C0;
static constexpr uint32_t REG_SPU_LEN             = 0x000000D0;
static constexpr uint32_t REG_SPU_AUX0            = 0x000000E0;
static constexpr uint32_t REG_SPU_AUX1            = 0x000000E4;
static constexpr uint32_t REG_SPU_AUX2            = 0x000000E8;
static constexpr uint32_t REG_SPU_AUX3            = 0x000000EC;
static constexpr uint32_t SPU_CAP_FP32_SCALAR     = 0x00004000;
static constexpr uint32_t SPU_CAP_Q8_HOLD         = 0x00008000;  // GEGLU_Q8, RMSNORM_Q8 and VPU MODE bit 5
static constexpr uint8_t  SPU_MODE_RMSNORM_MUL   = 0x10;
static constexpr uint8_t  SPU_MODE_ROPE_NEOX     = 0x11;
static constexpr uint8_t  SPU_MODE_SOFTMAX       = 0x12;
static constexpr uint8_t  SPU_MODE_GEGLU         = 0x13;
static constexpr uint8_t  SPU_MODE_GEGLU_Q8      = 0x14;
static constexpr uint8_t  SPU_MODE_RMSNORM_Q8    = 0x15;  // one row only
static constexpr int      SPU_VERIFY_COUNT       = 4;     // modes that verify runs: 0x10-0x13
static constexpr int      SPU_MODE_COUNT         = 6;
static constexpr size_t   SPU_MAX_ELEMS          = 16384;
static constexpr int64_t  SPU_HOLD_MAX_ELEMS     = 8192;
static constexpr int64_t  SPU_ROPE_MAX_DIM       = 256;
static constexpr int64_t  SPU_SOFTMAX_MAX_N      = 4096;
static constexpr size_t   SPU_GELU_BYTES         = 65536U * sizeof(uint16_t);
static constexpr uint32_t SPU_CTRL_DONE          = 1U << 1;
static constexpr uint32_t SPU_CTRL_ERROR         = 1U << 2;
static constexpr uint32_t SPU_CTRL_HOLD_VALID    = 1U << 16;  // after a Q8 command exactly one of these two is set
static constexpr uint32_t SPU_CTRL_HOLD_BAD      = 1U << 17;  // Q8 not usable (NaN/Inf, scale range); OUT is right
static constexpr uint32_t SPU_STREAM_P3_LOCK     = 1U << 5;  // SPU_STREAM_STATUS bit 5: P3 bank lock valid
static constexpr long long SPU_TIMEOUT_US        = 100000;
static constexpr int      SPU_VERIFY_LOG_MAX     = 5;
static_assert(SPU_ROPE_MAX_DIM * sizeof(float) == SPU_ROPE_SET_BYTES, "ROPE set holds 128 {cos, sin} pairs");
static_assert(SPU_MAX_ELEMS * sizeof(float) == SPU_OPS_OUT_BASE - SPU_INB_BASE, "INB window size");
static_assert(SPU_MAX_ELEMS / 8U == 0x800U, "MASK window holds 16384 bits");
static_assert(SPU_GELU_BASE + SPU_GELU_BYTES <= VPU_MAP_BYTES, "GELU window inside the VPU map");
// TASK P1b: FPGA_SPU_READ=zdma copies OUT reads of at least SPU_ZDMA_MIN_BYTES to this DDR staging area.
static constexpr uint32_t SPU_OPS_OUT_DDR_OFF       = 0x003E0000;  // DDR staging for ZDMA OUT readback
static constexpr uint32_t SPU_OPS_OUT_DDR_BYTES     = 0x00010000;
static constexpr size_t   SPU_ZDMA_MIN_BYTES    = 2048;
static_assert(SPU_OPS_OUT_DDR_BYTES == SPU_MAX_ELEMS * sizeof(float), "OUT staging holds a full OUT window");
static_assert(SPU_OPS_OUT_DDR_OFF >= ZDMA_CHAIN_DST_OFF + ZDMA_CHAIN_MAX * sizeof(zdma_linear_dscr_t), "OUT staging overlaps ZDMA chain descriptors");
static_assert(SPU_OPS_OUT_DDR_OFF + SPU_OPS_OUT_DDR_BYTES <= DDR_REQUIRED_BYTES, "OUT staging inside the existing DDR map");
static_assert((SPU_OPS_OUT_DDR_OFF & 0xFFFU) == 0U, "OUT staging page aligned");

extern "C" ggml_fp16_t ggml_table_gelu_f16[1 << 16];  // vec.cpp, filled by ggml_cpu_init

struct spu_env_t {
    int  ops;        // FPGA_SPU_OPS: unset or "1" = 1, "0" = 0
    int  verify;     // FPGA_SPU_VERIFY=1, only with ops
    int  rope_form;  // FPGA_SPU_ROPE_FORM 0/1/2, default 1
    int  hold;       // FPGA_SPU_HOLD: unset or "1" = 1, "0" = 0
    bool bad_ops;
    bool bad_form;
    bool bad_hold;
};

static const spu_env_t & spu_env(void) {
    static const spu_env_t env = [] {
        spu_env_t   e{};
        const char * ops = getenv("FPGA_SPU_OPS");
        e.ops            = 1;
        if (ops != nullptr && strcmp(ops, "0") == 0) {
            e.ops = 0;
        } else if (ops != nullptr && strcmp(ops, "1") != 0) {
            e.bad_ops = true;
        }
        const char * verify = getenv("FPGA_SPU_VERIFY");
        e.verify            = e.ops != 0 && verify != nullptr && strcmp(verify, "1") == 0 ? 1 : 0;
        const char * form   = getenv("FPGA_SPU_ROPE_FORM");
        e.rope_form         = 1;
        if (form != nullptr) {
            if (strcmp(form, "0") == 0 || strcmp(form, "1") == 0 || strcmp(form, "2") == 0) {
                e.rope_form = form[0] - '0';
            } else {
                e.bad_form = true;
            }
        }
        const char * hold = getenv("FPGA_SPU_HOLD");
        e.hold            = hold == nullptr || strcmp(hold, "0") != 0 ? 1 : 0;
        e.bad_hold        = hold != nullptr && strcmp(hold, "0") != 0 && strcmp(hold, "1") != 0;
        return e;
    }();
    return env;
}

extern "C" int fpga_spu_ops_env_enabled(void) {
    return spu_env().ops;
}

extern "C" int fpga_spu_verify_env_enabled(void) {
    return spu_env().verify;
}

struct spu_mode_stats_t {
    long long calls;
    long long us;
    long long in_bytes;
    long long out_bytes;
    long long read_us;     // OUT readback time inside spu_run
    long long zdma_reads;
    long long mmio_reads;
};

struct spu_rope_slot_t {
    bool         valid;
    int64_t      pos;
    int32_t      params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    const void * freq_factors;
    uint64_t     last_use;
};

struct spu_verify_stats_t {
    long long compared;
    long long mismatches;
};

static bool                g_spu_ready        = false;  // set by fpga_spu_ops_init when enabled and admitted
static bool                g_spu_gelu_loaded  = false;
static bool                g_spu_read_zdma    = false;  // FPGA_SPU_READ=zdma, read once in fpga_spu_ops_init
static spu_mode_stats_t   g_spu_stats[SPU_MODE_COUNT];
static long long           g_spu_errors       = 0;
static long long           g_spu_decode_calls = 0;
static long long           g_spu_rope_writes  = 0;
static spu_rope_slot_t    g_spu_rope_slots[2];
static uint64_t            g_spu_rope_tick    = 0;
static bool                g_spu_hold_enabled = false;    // set by fpga_spu_ops_init
static const ggml_tensor * g_spu_hold_tensor  = nullptr;  // the result the PL holds as Q8
static int                 g_spu_hold_uses    = 0;        // matmuls that still have to read it; 0 = no hold
static long long           g_spu_hold_ops     = 0;
static long long           g_spu_hold_bad     = 0;
static long long           g_spu_hold_dropped = 0;
static spu_verify_stats_t g_spu_verify[SPU_VERIFY_COUNT];
static std::vector<uint8_t> g_spu_verify_buf;
alignas(64) static float   g_spu_in[SPU_MAX_ELEMS];
alignas(64) static float   g_spu_inb[SPU_MAX_ELEMS];
alignas(64) static float   g_spu_out[SPU_MAX_ELEMS];
alignas(64) static uint8_t g_spu_mask[SPU_MAX_ELEMS / 8U];
alignas(64) static float   g_spu_rope[SPU_ROPE_MAX_DIM];

static const char * spu_mode_name(uint8_t mode) {
    switch (mode) {
        case SPU_MODE_RMSNORM_MUL: return "RMSNORM_MUL";
        case SPU_MODE_ROPE_NEOX:   return "ROPE_NEOX";
        case SPU_MODE_SOFTMAX:     return "SOFTMAX";
        case SPU_MODE_GEGLU:       return "GEGLU";
        case SPU_MODE_GEGLU_Q8:    return "GEGLU_Q8";
        case SPU_MODE_RMSNORM_Q8:  return "RMSNORM_Q8";
        default:                    return "UNKNOWN";
    }
}

static const char * spu_error_name(uint32_t code) {
    switch (code) {
        case 1:  return "BAD_MODE";
        case 2:  return "BAD_LENGTH";
        case 3:  return "RANGE";
        case 5:  return "STREAM_BUSY";
        default: return "UNKNOWN";
    }
}

// In fpga_init after the identity reads. Enabled and no FP32_SCALAR cap: fatal.
static void fpga_spu_ops_init(uint32_t spu_caps) {
    const spu_env_t & env = spu_env();
    if (env.bad_ops) {
        fpga_fatal("FPGA_SPU_OPS must be 0 or 1");
    }
    if (env.bad_form) {
        fpga_fatal("FPGA_SPU_ROPE_FORM must be 0, 1 or 2");
    }
    if (env.bad_hold) {
        fpga_fatal("FPGA_SPU_HOLD must be 0 or 1");
    }
    const char * read = getenv("FPGA_SPU_READ");
    if (read == nullptr || strcmp(read, "mmio") == 0) {
        g_spu_read_zdma = false;
    } else if (strcmp(read, "zdma") == 0) {
        g_spu_read_zdma = true;
    } else {
        fpga_fatal("FPGA_SPU_READ must be mmio or zdma (got '%s')", read);
    }
    // Verify mode and FPGA_OP_DUMP read every result from DDR, so nothing may stay in the PL.
    const char * dump  = getenv("FPGA_OP_DUMP");
    g_spu_hold_enabled = env.ops != 0 && env.hold != 0 && env.verify == 0 && (dump == nullptr || dump[0] == '\0') &&
                         (spu_caps & SPU_CAP_Q8_HOLD) != 0U;
    fpga_log_line(true, "SPU_OPS_INIT", true,
                  "enabled=%d rope_form=%d verify=%d spu_caps=0x%08x vpu_mapped=0x%zx read=%s zdma_min_bytes=%zu "
                  "q8_hold=%d",
                  env.ops, env.rope_form, env.verify, spu_caps, g_vpu_map_size, g_spu_read_zdma ? "zdma" : "mmio",
                  SPU_ZDMA_MIN_BYTES, g_spu_hold_enabled ? 1 : 0);
    if (env.ops == 0) {
        return;
    }
    if ((spu_caps & SPU_CAP_FP32_SCALAR) == 0U) {
        fpga_fatal("SPU fp32 modes missing: bitstream too old, or set FPGA_SPU_OPS=0");
    }
    if (g_vpu_map_size < VPU_MAP_BYTES) {
        fpga_fatal("SPU needs the VPU map to cover 0x%zx bytes, mapped=0x%zx", VPU_MAP_BYTES, g_vpu_map_size);
    }
    if (g_spu_read_zdma && (!dma_is_mapped() || !ddr_range_fits(SPU_OPS_OUT_DDR_OFF, SPU_OPS_OUT_DDR_BYTES))) {
        fpga_fatal("FPGA_SPU_READ=zdma needs the ZDMA channel and DDR 0x%08x+0x%x mapped (dma_mapped=%d ddr_mapped=0x%zx)",
                   SPU_OPS_OUT_DDR_OFF, SPU_OPS_OUT_DDR_BYTES, dma_is_mapped() ? 1 : 0, g_ddr_map_size);
    }
    g_spu_ready = true;
}

// RTL §3.5 step 1 and the RTL start gate: QUIESCENT (bit 4) = 1 and P3 bank lock valid (bit 5) = 0.
static void spu_wait_quiescent(uint8_t mode) {
    const long long t0 = monotonic_now_us();
    for (;;) {
        const uint32_t status = vpu_rd32(REG_SPU_STREAM_STATUS);
        if ((status & SPU_STREAM_STATUS_QUIESCENT) != 0U && (status & SPU_STREAM_P3_LOCK) == 0U) {
            return;
        }
        if (monotonic_now_us() - t0 > SPU_TIMEOUT_US) {
            fpga_fatal("SPU mode=%s: stream gate not open after %lld us, SPU_STREAM_STATUS=0x%08x "
                       "(need bit4=1 bit5=0)", spu_mode_name(mode), SPU_TIMEOUT_US, status);
        }
    }
}

// Copies bytes (a multiple of 4) from a device mapping: 32-byte ldp/stp pairs, then 64- and 32-bit reads.
static void spu_copy_from_device(const volatile uint8_t * src, float * dst, size_t bytes) {
    uint8_t * d = reinterpret_cast<uint8_t *>(dst);
    size_t    i = 0;
#if defined(__aarch64__)
    for (; bytes - i >= 32U; i += 32U) {
        __asm__ __volatile__("ldp q16, q17, [%1]\n\tstp q16, q17, [%0]"
                             : : "r"(d + i), "r"(src + i) : "v16", "v17", "memory");
    }
#endif
    for (; bytes - i >= sizeof(uint64_t); i += sizeof(uint64_t)) {
        const uint64_t word = *reinterpret_cast<const volatile uint64_t *>(src + i);
        memcpy(d + i, &word, sizeof(word));
    }
    for (; i < bytes; i += sizeof(uint32_t)) {
        const uint32_t word = *reinterpret_cast<const volatile uint32_t *>(src + i);
        memcpy(d + i, &word, sizeof(word));
    }
}

// OUT readback. FPGA_SPU_READ=zdma and at least SPU_ZDMA_MIN_BYTES: ZDMA OUT -> DDR staging, then ldp from the
// uncached DDR map (fpga_dma_copy_one already syncs device->cpu). Otherwise 128-bit MMIO from the OUT window.
// A busy channel or a failed copy is fatal; there is no MMIO fallback. Returns true when ZDMA was used.
static bool spu_read_out(uint8_t mode, float * dst, size_t n) {
    const size_t bytes = n * sizeof(float);
    if (g_spu_read_zdma && bytes >= SPU_ZDMA_MIN_BYTES) {
        const uint32_t ctrl2 = g_dma->ZDMA_CH_CTRL2;
        if ((ctrl2 & ZDMA_CTRL2_EN) != 0U) {
            ++g_spu_errors;
            fpga_fatal("SPU ZDMA read: channel busy at SPU call mode=%s bytes=%zu ctrl2=0x%08x",
                       spu_mode_name(mode), bytes, ctrl2);
        }
        if (!fpga_dma_copy(LMM_BASE_PHYS + (uint64_t) SPU_OPS_OUT_BASE, DDR_BASE_PHYS + (uint64_t) SPU_OPS_OUT_DDR_OFF, bytes,
                           "SPU_OPS_OUT")) {
            ++g_spu_errors;
            fpga_fatal("SPU ZDMA read failed bytes=%zu mode=%s", bytes, spu_mode_name(mode));
        }
        spu_copy_from_device(ddr_ptr(SPU_OPS_OUT_DDR_OFF, bytes), dst, bytes);
        return true;
    }
    spu_copy_from_device(g_vpu + SPU_OPS_OUT_BASE, dst, bytes);
    return false;
}

// RTL §3.5 steps 3-7: MODE/LEN/AUX, CTRL=1, poll done/error, OUT readback into g_spu_out, CTRL=2.
// Error 5 STREAM_BUSY is a contract bug: always fatal, never retried.
// Returns true when a Q8 mode left a usable copy in the PL; OUT is then not read.
static bool spu_run(uint8_t mode, uint32_t len, uint32_t aux0, uint32_t aux1, uint32_t aux2, uint32_t aux3,
                     size_t out_n) {
    vpu_wr32(REG_SPU_MODE, mode);
    vpu_wr32(REG_SPU_LEN, len);
    vpu_wr32(REG_SPU_AUX0, aux0);
    vpu_wr32(REG_SPU_AUX1, aux1);
    vpu_wr32(REG_SPU_AUX2, aux2);
    vpu_wr32(REG_SPU_AUX3, aux3);
    mmio_fence();
    vpu_wr32(REG_SPU_CTRL, CTRL_START);
    const long long t0     = monotonic_now_us();
    uint32_t        status = 0;
    for (;;) {
        status = vpu_rd32(REG_SPU_CTRL);
        if ((status & (SPU_CTRL_DONE | SPU_CTRL_ERROR)) != 0U) {
            break;
        }
        if (monotonic_now_us() - t0 > SPU_TIMEOUT_US) {
            ++g_spu_errors;
            fpga_fatal("SPU timeout mode=%s len=%u aux0=0x%08x aux1=0x%08x aux2=0x%08x aux3=0x%08x ctrl=0x%08x",
                       spu_mode_name(mode), len, aux0, aux1, aux2, aux3, status);
        }
    }
    if ((status & SPU_CTRL_ERROR) != 0U) {
        ++g_spu_errors;
        const uint32_t code = (status >> 8) & 0xFFU;
        fpga_fatal("SPU error code=%u (%s) mode=%s len=%u aux0=0x%08x aux1=0x%08x aux2=0x%08x aux3=0x%08x "
                   "ctrl=0x%08x", code, spu_error_name(code), spu_mode_name(mode), len, aux0, aux1, aux2, aux3,
                   status);
    }
    mmio_fence();
    // The other modes leave the hold bits as an older Q8 command set them.
    bool held = false;
    if (mode == SPU_MODE_GEGLU_Q8 || mode == SPU_MODE_RMSNORM_Q8) {
        const uint32_t hold = status & (SPU_CTRL_HOLD_VALID | SPU_CTRL_HOLD_BAD);
        if (hold != SPU_CTRL_HOLD_VALID && hold != SPU_CTRL_HOLD_BAD) {
            ++g_spu_errors;
            fpga_fatal("SPU mode=%s len=%u: hold bits 16/17 not exclusive after DONE, ctrl=0x%08x",
                       spu_mode_name(mode), len, status);
        }
        held = hold == SPU_CTRL_HOLD_VALID;
        ++(held ? g_spu_hold_ops : g_spu_hold_bad);
    }
    if (!held) {
        const long long     r0   = monotonic_now_us();
        const bool          zdma = spu_read_out(mode, g_spu_out, out_n);
        spu_mode_stats_t & st   = g_spu_stats[mode - SPU_MODE_RMSNORM_MUL];
        st.read_us += monotonic_now_us() - r0;
        if (zdma) {
            st.zdma_reads++;
        } else {
            st.mmio_reads++;
        }
    }
    vpu_wr32(REG_SPU_CTRL, CTRL_CLEAR_DONE);
    return held;
}

struct spu_call_t {
    uint8_t       mode;
    uint32_t      len;
    uint32_t      aux0, aux1, aux2, aux3;
    size_t        in_n;       // g_spu_in -> SPU_IN
    size_t        inb_n;      // g_spu_inb -> INB, 0 = none
    bool          mask;       // g_spu_mask -> MASK (n bits)
    int           rope_set;   // g_spu_rope -> ROPE set, -1 = none
    size_t        out_n;      // OUT -> g_spu_out
};

// Round SPU data writes up to whole 32-byte ldp/stp pairs so every MMIO store carries full 128-bit
// strobes (narrow strobes are not XSim-tested on the SPU). Padding bytes are stale buffer data, ignored by RTL.
static constexpr size_t SPU_STORE_ALIGN = 32U;
static_assert(sizeof(g_spu_in) % SPU_STORE_ALIGN == 0 && sizeof(g_spu_inb) % SPU_STORE_ALIGN == 0 &&
              sizeof(g_spu_mask) % SPU_STORE_ALIGN == 0, "padded SPU stores stay inside the host buffers");

static size_t spu_store_bytes(size_t bytes) {
    return (bytes + SPU_STORE_ALIGN - 1U) & ~(SPU_STORE_ALIGN - 1U);
}

// Returns true when the result stays in the PL; g_spu_out is then not written.
static bool spu_call(const spu_call_t & c, bool decode) {
    const long long t0 = monotonic_now_us();
    spu_wait_quiescent(c.mode);
    long long    in_bytes  = 0;
    const size_t in_store  = spu_store_bytes(c.in_n * sizeof(float));
    fpga_p2_residency_store(g_vpu + SPU_IN_BASE, reinterpret_cast<const uint8_t *>(g_spu_in), in_store);
    in_bytes += (long long) in_store;
    if (c.inb_n > 0) {
        const size_t inb_store = spu_store_bytes(c.inb_n * sizeof(float));
        fpga_p2_residency_store(g_vpu + SPU_INB_BASE, reinterpret_cast<const uint8_t *>(g_spu_inb), inb_store);
        in_bytes += (long long) inb_store;
    }
    if (c.mask) {
        const size_t mask_bytes = spu_store_bytes(((size_t) c.len + 7U) / 8U);
        fpga_p2_residency_store(g_vpu + SPU_MASK_BASE, g_spu_mask, mask_bytes);
        in_bytes += (long long) mask_bytes;
    }
    if (c.rope_set >= 0) {
        fpga_p2_residency_store(g_vpu + SPU_ROPE_BASE + (uint32_t) c.rope_set * SPU_ROPE_SET_BYTES,
                                reinterpret_cast<const uint8_t *>(g_spu_rope), (size_t) c.len * sizeof(float));
        in_bytes += (long long) ((size_t) c.len * sizeof(float));
        ++g_spu_rope_writes;
    }
    const bool held = spu_run(c.mode, c.len, c.aux0, c.aux1, c.aux2, c.aux3, c.out_n);
    spu_mode_stats_t & st = g_spu_stats[c.mode - SPU_MODE_RMSNORM_MUL];
    st.calls++;
    st.us += monotonic_now_us() - t0;
    st.in_bytes += in_bytes;
    if (!held) {
        st.out_bytes += (long long) (c.out_n * sizeof(float));
    }
    if (decode) {
        ++g_spu_decode_calls;
    }
    return held;
}

static inline uint32_t spu_f32_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void spu_require_f32_rows(const ggml_tensor * t, const char * op, const char * role) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        fpga_fatal("SPU %s: %s must be F32 with contiguous rows (type=%s)", op, role,
                   t != nullptr ? ggml_type_name(t->type) : "null");
    }
}

// Row (i1, i2, i3) of t: rows are gathered and scattered with nb1/nb2/nb3.
static inline size_t spu_row_off(const ggml_tensor * t, int64_t r) {
    const int64_t i1 = r % t->ne[1];
    const int64_t i2 = (r / t->ne[1]) % t->ne[2];
    const int64_t i3 = r / (t->ne[1] * t->ne[2]);
    return (size_t) (i1 * (int64_t) t->nb[1] + i2 * (int64_t) t->nb[2] + i3 * (int64_t) t->nb[3]);
}

static bool spu_rms_fusable(const ggml_cgraph * g, int node_n) {
    if (node_n + 1 >= g->n_nodes || g->use_counts == nullptr || g->visited_hash_set.size == 0) {
        return false;
    }
    const ggml_tensor * rms = g->nodes[node_n];
    const ggml_tensor * mul = g->nodes[node_n + 1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != rms || mul->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w = mul->src[1];
    if (w == nullptr || w == rms || w->type != GGML_TYPE_F32 || w->ne[0] != rms->ne[0] ||
        ggml_nelements(w) != w->ne[0] || w->nb[0] != sizeof(float) || !ggml_are_same_shape(mul, rms)) {
        return false;
    }
    // The rms result has exactly one user (this MUL), is not a view and is not a graph output.
    return ggml_node_has_n_uses(g, node_n, 1);
}

extern "C" int fpga_spu_node_class(const struct ggml_cgraph * g, int node_n) {
    if (spu_env().ops == 0) {
        return 0;
    }
    const ggml_tensor * node = g->nodes[node_n];
    switch (node->op) {
        case GGML_OP_RMS_NORM:
            return spu_rms_fusable(g, node_n) ? 2 : 1;
        case GGML_OP_ROPE:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_GLU:             // non-GEGLU GLU is fatal in fpga_spu_run_node
        case GGML_OP_FLASH_ATTN_EXT:  // fatal: softmax would run on the CPU
            return 1;
        case GGML_OP_UNARY: {
            const ggml_unary_op u = ggml_get_unary_op(node);
            return u == GGML_UNARY_OP_GELU || u == GGML_UNARY_OP_GELU_ERF || u == GGML_UNARY_OP_GELU_QUICK ? 1 : 0;
        }
        default:
            return 0;
    }
}

// How many matmuls read g->nodes[out_n] when all its users are FPGA matmuls that can take the held copy, else 0.
static int spu_hold_users(const ggml_cgraph * g, int out_n) {
    const ggml_tensor * t = g->nodes[out_n];
    if (!g_spu_hold_enabled || g_spu_hold_uses > 0 || g->use_counts == nullptr || g->visited_hash_set.size == 0 ||
        ggml_nelements(t) != t->ne[0] || t->ne[0] > SPU_HOLD_MAX_ELEMS) {
        return 0;
    }
    int uses = 0;
    for (int i = out_n + 1; i < g->n_nodes; ++i) {
        const ggml_tensor * node = g->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] != t) {
                continue;
            }
            if (s != 1 || !fpga_node_runs_on_fpga(node)) {
                return 0;
            }
            // Also false for a graph output, a view, and a user outside this graph view.
            if (ggml_node_has_n_uses(g, out_n, ++uses)) {
                return uses;
            }
        }
    }
    return 0;
}

// For the matmul about to run: true when the PL holds its src1. One use is taken.
static bool spu_hold_take(const ggml_tensor * src1) {
    if (g_spu_hold_uses == 0 || src1 != g_spu_hold_tensor) {
        return false;
    }
    --g_spu_hold_uses;
    return true;
}

// For a matmul that runs on the CPU: a held src1 was never written to DDR.
static void spu_hold_forbid_cpu(const ggml_tensor * src1) {
    if (g_spu_hold_uses > 0 && src1 == g_spu_hold_tensor) {
        fpga_fatal("SPU hold: %s is only in the PL but its matmul runs on the CPU", src1->name);
    }
}

// An aborted graph can leave a hold behind, and this graph may place another tensor at the same address.
extern "C" void fpga_spu_graph_begin(void) {
    if (g_spu_hold_uses > 0) {
        ++g_spu_hold_dropped;
        g_spu_hold_uses = 0;
    }
}

// Same rule as the TASK P0 profile: decode when the first RMS_NORM has one row.
static bool spu_graph_is_decode(const ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; ++i) {
        if (g->nodes[i]->op == GGML_OP_RMS_NORM) {
            return g->nodes[i]->src[0]->ne[1] == 1;
        }
    }
    return false;
}

// RMS_NORM, fused with the next MUL(rms, w) when fused. out_base: base address the out tensor's rows go to.
// q8 (one row only): ask the PL to hold the result; returns true when it does and out_base was not written.
static bool spu_rms_norm(const ggml_tensor * rms, const ggml_tensor * mul, uint8_t * out_base, bool decode, bool q8) {
    const ggml_tensor * src = rms->src[0];
    const ggml_tensor * out = mul != nullptr ? mul : rms;
    spu_require_f32_rows(src, "RMS_NORM", "src0");
    spu_require_f32_rows(rms, "RMS_NORM", "dst");
    spu_require_f32_rows(out, "RMS_NORM", "out");
    const int64_t n = src->ne[0];
    if (n <= 0 || n % 4 != 0 || (size_t) n > SPU_MAX_ELEMS) {
        fpga_fatal("SPU RMS_NORM: n=%lld must be a multiple of 4 and <= %zu", (long long) n, SPU_MAX_ELEMS);
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (mul != nullptr) {
        memcpy(g_spu_inb, mul->src[1]->data, (size_t) n * sizeof(float));
    } else {
        for (int64_t i = 0; i < n; ++i) {
            g_spu_inb[i] = 1.0f;
        }
    }
    const int64_t rows     = ggml_nrows(src);
    const int64_t per_call = (int64_t) SPU_MAX_ELEMS / n;
    const uint8_t * src_base = static_cast<const uint8_t *>(src->data);
    for (int64_t r0 = 0; r0 < rows; r0 += per_call) {
        const int64_t nr = std::min(per_call, rows - r0);
        for (int64_t r = 0; r < nr; ++r) {
            memcpy(g_spu_in + r * n, src_base + spu_row_off(src, r0 + r), (size_t) n * sizeof(float));
        }
        spu_call_t c{};
        c.mode     = q8 ? SPU_MODE_RMSNORM_Q8 : SPU_MODE_RMSNORM_MUL;
        c.len      = (uint32_t) n;
        c.aux0     = spu_f32_bits(eps);
        c.aux1     = (uint32_t) nr;
        c.in_n     = (size_t) (nr * n);
        c.inb_n    = (size_t) n;
        c.rope_set = -1;
        c.out_n    = (size_t) (nr * n);
        if (spu_call(c, decode)) {
            return true;
        }
        for (int64_t r = 0; r < nr; ++r) {
            memcpy(out_base + spu_row_off(out, r0 + r), g_spu_out + r * n, (size_t) n * sizeof(float));
        }
    }
    return false;
}

// Two ROPE table sets. Key: pos, all op_params words and the freq_factors (src2) pointer.
// A hit reuses the set; a miss overwrites the least recently used set. Returns the set; *write = table needed.
static int spu_rope_slot(const ggml_tensor * node, int64_t pos, bool * write) {
    const void * ff = node->src[2] != nullptr ? node->src[2]->data : nullptr;
    ++g_spu_rope_tick;
    for (int s = 0; s < 2; ++s) {
        spu_rope_slot_t & slot = g_spu_rope_slots[s];
        if (slot.valid && slot.pos == pos && slot.freq_factors == ff &&
            memcmp(slot.params, node->op_params, sizeof(slot.params)) == 0) {
            slot.last_use = g_spu_rope_tick;
            *write        = false;
            return s;
        }
    }
    const int s = !g_spu_rope_slots[0].valid ? 0 :
                  !g_spu_rope_slots[1].valid ? 1 :
                  (g_spu_rope_slots[0].last_use <= g_spu_rope_slots[1].last_use ? 0 : 1);
    spu_rope_slot_t & slot = g_spu_rope_slots[s];
    // The table is written by the next call; a failed call is fatal, so the key stays true.
    slot.valid        = true;
    slot.pos          = pos;
    slot.freq_factors = ff;
    memcpy(slot.params, node->op_params, sizeof(slot.params));
    slot.last_use = g_spu_rope_tick;
    *write        = true;
    return s;
}

static void spu_rope(const ggml_tensor * node, uint8_t * out_base, bool decode) {
    const ggml_tensor * src  = node->src[0];
    const ggml_tensor * posv = node->src[1];
    spu_require_f32_rows(src, "ROPE", "src0");
    spu_require_f32_rows(node, "ROPE", "dst");
    const int32_t n_dims = ((const int32_t *) node->op_params)[1];
    const int32_t mode   = ((const int32_t *) node->op_params)[2];
    const int64_t n      = node->ne[0];
    if ((mode & GGML_ROPE_TYPE_NEOX) == 0 || (mode & GGML_ROPE_TYPE_MROPE) != 0 || mode == GGML_ROPE_TYPE_VISION) {
        fpga_fatal("SPU ROPE: only NEOX is supported (mode=%d)", mode);
    }
    if (n_dims != n || n > SPU_ROPE_MAX_DIM || n % 8 != 0) {
        fpga_fatal("SPU ROPE: needs n_dims == ne0 <= %lld and ne0 %% 8 == 0 (n_dims=%d ne0=%lld)",
                   (long long) SPU_ROPE_MAX_DIM, n_dims, (long long) n);
    }
    if (posv == nullptr || posv->type != GGML_TYPE_I32 || posv->ne[0] < src->ne[2]) {
        fpga_fatal("SPU ROPE: positions must be I32 with ne0 >= ne2");
    }
    if (node->src[2] != nullptr && (node->src[2]->type != GGML_TYPE_F32 || node->src[2]->ne[0] < n_dims / 2)) {
        fpga_fatal("SPU ROPE: freq_factors must be F32 with ne0 >= n_dims/2");
    }
    const int32_t * pos      = static_cast<const int32_t *>(posv->data);
    const int64_t   heads    = src->ne[1];
    const int64_t   per_call = (int64_t) SPU_MAX_ELEMS / n;
    const uint8_t * src_base = static_cast<const uint8_t *>(src->data);
    const uint32_t  form     = (uint32_t) spu_env().rope_form;
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            bool      write = false;
            const int set   = spu_rope_slot(node, pos[i2], &write);
            if (write) {
                ggml_cpu_rope_cache_for_node(node, pos[i2], g_spu_rope);
            }
            for (int64_t h0 = 0; h0 < heads; h0 += per_call) {
                const int64_t nh = std::min(per_call, heads - h0);
                for (int64_t h = 0; h < nh; ++h) {
                    memcpy(g_spu_in + h * n,
                           src_base + (h0 + h) * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3],
                           (size_t) n * sizeof(float));
                }
                spu_call_t c{};
                c.mode     = SPU_MODE_ROPE_NEOX;
                c.len      = (uint32_t) n;
                c.aux0     = (uint32_t) set;
                c.aux1     = (uint32_t) nh | (form << 16);
                c.in_n     = (size_t) (nh * n);
                c.rope_set = write ? set : -1;
                c.out_n    = (size_t) (nh * n);
                spu_call(c, decode);
                write = false;
                for (int64_t h = 0; h < nh; ++h) {
                    memcpy(out_base + (h0 + h) * node->nb[1] + i2 * node->nb[2] + i3 * node->nb[3],
                           g_spu_out + h * n, (size_t) n * sizeof(float));
                }
            }
        }
    }
}

static void spu_soft_max(const ggml_tensor * node, uint8_t * out_base, bool decode) {
    const ggml_tensor * src  = node->src[0];
    const ggml_tensor * mask = node->src[1];
    spu_require_f32_rows(src, "SOFT_MAX", "src0");
    spu_require_f32_rows(node, "SOFT_MAX", "dst");
    float scale;
    float max_bias;
    memcpy(&scale, (const float *) node->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) node->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        fpga_fatal("SPU SOFT_MAX: max_bias=%g (ALiBi) is not supported", (double) max_bias);
    }
    if (node->src[2] != nullptr) {
        fpga_fatal("SPU SOFT_MAX: attention sinks (src2) are not supported");
    }
    const int64_t n = src->ne[0];
    if (n <= 0 || n % 4 != 0 || n > SPU_SOFTMAX_MAX_N) {
        fpga_fatal("SPU SOFT_MAX: n_kv=%lld must be a multiple of 4 and <= %lld", (long long) n,
                   (long long) SPU_SOFTMAX_MAX_N);
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) {
            fpga_fatal("SPU SOFT_MAX: mask type %s is not F32/F16", ggml_type_name(mask->type));
        }
        if (mask->ne[0] < n || mask->ne[1] < src->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->nb[0] != ggml_type_size(mask->type)) {
            fpga_fatal("SPU SOFT_MAX: mask shape %lldx%lldx%lldx%lld not supported (one mask row per token)",
                       (long long) mask->ne[0], (long long) mask->ne[1], (long long) mask->ne[2],
                       (long long) mask->ne[3]);
        }
    }
    const int64_t   heads    = src->ne[2];
    const int64_t   per_call = (int64_t) SPU_MAX_ELEMS / n;
    const uint8_t * src_base = static_cast<const uint8_t *>(src->data);
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
            if (mask != nullptr) {
                memset(g_spu_mask, 0, sizeof(g_spu_mask));
                const uint8_t * row = static_cast<const uint8_t *>(mask->data) + i1 * mask->nb[1];
                for (int64_t j = 0; j < n; ++j) {
                    bool keep;
                    if (mask->type == GGML_TYPE_F32) {
                        uint32_t bits;
                        memcpy(&bits, row + j * sizeof(float), sizeof(bits));
                        if (bits != 0x00000000U && bits != 0xFF800000U) {
                            fpga_fatal("SPU SOFT_MAX: mask value not 0/-inf (row=%lld col=%lld bits=0x%08x)",
                                       (long long) i1, (long long) j, bits);
                        }
                        keep = bits == 0U;
                    } else {
                        uint16_t bits;
                        memcpy(&bits, row + j * sizeof(uint16_t), sizeof(bits));
                        if (bits != 0x0000U && bits != 0xFC00U) {
                            fpga_fatal("SPU SOFT_MAX: mask value not 0/-inf (row=%lld col=%lld f16=0x%04x)",
                                       (long long) i1, (long long) j, bits);
                        }
                        keep = bits == 0U;
                    }
                    if (keep) {
                        g_spu_mask[j >> 3] |= (uint8_t) (1U << (j & 7));
                    }
                }
            }
            bool mask_pending = mask != nullptr;
            for (int64_t h0 = 0; h0 < heads; h0 += per_call) {
                const int64_t nh = std::min(per_call, heads - h0);
                for (int64_t h = 0; h < nh; ++h) {
                    memcpy(g_spu_in + h * n, src_base + i1 * src->nb[1] + (h0 + h) * src->nb[2] + i3 * src->nb[3],
                           (size_t) n * sizeof(float));
                }
                spu_call_t c{};
                c.mode     = SPU_MODE_SOFTMAX;
                c.len      = (uint32_t) n;
                c.aux0     = spu_f32_bits(scale);
                c.aux1     = (uint32_t) nh;
                c.aux2     = mask != nullptr ? 1U : 0U;
                c.in_n     = (size_t) (nh * n);
                c.mask     = mask_pending;
                c.rope_set = -1;
                c.out_n    = (size_t) (nh * n);
                spu_call(c, decode);
                mask_pending = false;
                for (int64_t h = 0; h < nh; ++h) {
                    memcpy(out_base + i1 * node->nb[1] + (h0 + h) * node->nb[2] + i3 * node->nb[3],
                           g_spu_out + h * n, (size_t) n * sizeof(float));
                }
            }
        }
    }
}

// GELU table: written once, at the first GEGLU call, and read back once.
static void spu_gelu_table_load(void) {
    const long long t0 = monotonic_now_us();
    spu_wait_quiescent(SPU_MODE_GEGLU);
    const uint8_t * table = reinterpret_cast<const uint8_t *>(ggml_table_gelu_f16);
    fpga_p2_residency_store(g_vpu + SPU_GELU_BASE, table, SPU_GELU_BYTES);
    mmio_fence();
    uint8_t      actual = 0;
    const size_t at     = fpga_p2_residency_mismatch(g_vpu + SPU_GELU_BASE, table, SPU_GELU_BYTES, &actual);
    if (at != SPU_GELU_BYTES) {
        fpga_fatal("SPU GELU table readback mismatch at byte %zu: expected 0x%02x got 0x%02x", at, table[at],
                   actual);
    }
    g_spu_gelu_loaded = true;
    fpga_log_line(true, "SPU_GELU_TABLE", true, "bytes=%zu us=%lld readback=ok", SPU_GELU_BYTES,
                  monotonic_now_us() - t0);
}

// q8: as in spu_rms_norm.
static bool spu_geglu(const ggml_tensor * node, uint8_t * out_base, bool decode, bool q8) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (ggml_get_glu_op(node) != GGML_GLU_OP_GEGLU) {
        fpga_fatal("SPU: GLU op %s must not run on the CPU and is not supported by SPU",
                   ggml_glu_op_name(ggml_get_glu_op(node)));
    }
    if (b == nullptr || ggml_get_op_params_i32(node, 1) != 0) {
        fpga_fatal("SPU GEGLU: needs split gate/up inputs and swapped == 0");
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(node) ||
        ggml_nelements(a) != ggml_nelements(node) || ggml_nelements(b) != ggml_nelements(node)) {
        fpga_fatal("SPU GEGLU: gate, up and dst must be F32, contiguous and the same size");
    }
    const int64_t total = ggml_nelements(node);
    if (total % 4 != 0) {
        fpga_fatal("SPU GEGLU: %lld elements is not a multiple of 4", (long long) total);
    }
    if (!g_spu_gelu_loaded) {
        spu_gelu_table_load();
    }
    const float * pa = static_cast<const float *>(a->data);
    const float * pb = static_cast<const float *>(b->data);
    float *       po = reinterpret_cast<float *>(out_base);
    for (int64_t e0 = 0; e0 < total; e0 += (int64_t) SPU_MAX_ELEMS) {
        const int64_t ne = std::min((int64_t) SPU_MAX_ELEMS, total - e0);
        memcpy(g_spu_in, pa + e0, (size_t) ne * sizeof(float));
        memcpy(g_spu_inb, pb + e0, (size_t) ne * sizeof(float));
        spu_call_t c{};
        c.mode     = q8 ? SPU_MODE_GEGLU_Q8 : SPU_MODE_GEGLU;
        c.len      = (uint32_t) ne;
        c.in_n     = (size_t) ne;
        c.inb_n    = (size_t) ne;
        c.rope_set = -1;
        c.out_n    = (size_t) ne;
        if (spu_call(c, decode)) {
            return true;
        }
        memcpy(po + e0, g_spu_out, (size_t) ne * sizeof(float));
    }
    return false;
}

// The tensor the SPU result lands in: the MUL for a fused RMS_NORM, else the node.
static const ggml_tensor * spu_out_tensor(const ggml_cgraph * g, int node_n, int cls) {
    return cls == 2 ? g->nodes[node_n + 1] : g->nodes[node_n];
}

// out_base: dst data (normal run) or the verify scratch copy (same byte layout as the out tensor).
// hold_users > 0: that many matmuls can read the result from the PL.
static void spu_dispatch(const ggml_cgraph * g, int node_n, int cls, uint8_t * out_base, int hold_users) {
    if (!g_spu_ready) {
        fpga_fatal("SPU op %s requested (FPGA_SPU_OPS=1) but SPU is not initialized",
                   ggml_op_name(g->nodes[node_n]->op));
    }
    const ggml_tensor * node   = g->nodes[node_n];
    const bool          decode = spu_graph_is_decode(g);
    bool                held   = false;
    pthread_mutex_lock(&g_mutex);
    switch (node->op) {
        case GGML_OP_RMS_NORM:
            held = spu_rms_norm(node, cls == 2 ? g->nodes[node_n + 1] : nullptr, out_base, decode, hold_users > 0);
            break;
        case GGML_OP_ROPE:
            spu_rope(node, out_base, decode);
            break;
        case GGML_OP_SOFT_MAX:
            spu_soft_max(node, out_base, decode);
            break;
        case GGML_OP_GLU:
            held = spu_geglu(node, out_base, decode, hold_users > 0);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            fpga_fatal("SPU: FLASH_ATTN_EXT would run softmax on the CPU; run with -fa off or set FPGA_SPU_OPS=0");
            break;
        case GGML_OP_UNARY:
            fpga_fatal("SPU: UNARY %s must not run on the CPU and is not supported by SPU",
                       ggml_unary_op_name(ggml_get_unary_op(node)));
            break;
        default:
            fpga_fatal("SPU: op %s has no SPU mapping", ggml_op_name(node->op));
            break;
    }
    if (held) {
        g_spu_hold_tensor = spu_out_tensor(g, node_n, cls);
        g_spu_hold_uses   = hold_users;
    }
    pthread_mutex_unlock(&g_mutex);
}

extern "C" void fpga_spu_run_node(const struct ggml_cgraph * g, int node_n) {
    const int cls = fpga_spu_node_class(g, node_n);
    spu_dispatch(g, node_n, cls, static_cast<uint8_t *>(spu_out_tensor(g, node_n, cls)->data),
                 spu_hold_users(g, cls == 2 ? node_n + 1 : node_n));
}

static int spu_verify_index(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_RMS_NORM: return 0;
        case GGML_OP_ROPE:     return 1;
        case GGML_OP_SOFT_MAX: return 2;
        default:               return 3;
    }
}

extern "C" void fpga_spu_verify_begin(const struct ggml_cgraph * g, int node_n) {
    const int           cls = fpga_spu_node_class(g, node_n);
    const ggml_tensor * out = spu_out_tensor(g, node_n, cls);
    g_spu_verify_buf.assign(ggml_nbytes(out), 0);
    spu_dispatch(g, node_n, cls, g_spu_verify_buf.data(), 0);
}

// After every thread computed the node(s) on the CPU: compare dst with the SPU copy, bit by bit.
// Two NaNs match (NaN payload is not part of the contract). The output keeps the CPU result.
extern "C" void fpga_spu_verify_end(const struct ggml_cgraph * g, int node_n) {
    const int             cls  = fpga_spu_node_class(g, node_n);
    const ggml_tensor *   out  = spu_out_tensor(g, node_n, cls);
    const int             vi   = spu_verify_index(g->nodes[node_n]);
    spu_verify_stats_t & st   = g_spu_verify[vi];
    const uint8_t *       cpu  = static_cast<const uint8_t *>(out->data);
    const uint8_t *       spu  = g_spu_verify_buf.data();
    const int64_t         rows = ggml_nrows(out);
    for (int64_t r = 0; r < rows; ++r) {
        const size_t off = spu_row_off(out, r);
        for (int64_t i = 0; i < out->ne[0]; ++i) {
            uint32_t cb;
            uint32_t sb;
            memcpy(&cb, cpu + off + (size_t) i * sizeof(float), sizeof(cb));
            memcpy(&sb, spu + off + (size_t) i * sizeof(float), sizeof(sb));
            ++st.compared;
            const bool both_nan = (cb & 0x7FFFFFFFU) > 0x7F800000U && (sb & 0x7FFFFFFFU) > 0x7F800000U;
            if (cb != sb && !both_nan) {
                if (st.mismatches < SPU_VERIFY_LOG_MAX) {
                    fpga_log_line(true, "SPU_VERIFY", true, "op=%s node=%s index=%lld cpu_bits=0x%08x spu_bits=0x%08x",
                                  spu_mode_name((uint8_t) (SPU_MODE_RMSNORM_MUL + vi)), out->name,
                                  (long long) (r * out->ne[0] + i), cb, sb);
                }
                ++st.mismatches;
            }
        }
    }
}

// fpga_cleanup: per-mode cost, totals and verify results.
static void fpga_spu_ops_log(long long decode_tokens) {
    if (!g_spu_ready) {
        return;
    }
    long long total = 0;
    for (int m = 0; m < SPU_MODE_COUNT; ++m) {
        const spu_mode_stats_t & st = g_spu_stats[m];
        if (m >= SPU_VERIFY_COUNT && st.calls == 0) {
            continue;  // Q8 modes not used in this run
        }
        total += st.calls;
        char extra[48] = "";
        if (m + SPU_MODE_RMSNORM_MUL == SPU_MODE_ROPE_NEOX) {
            snprintf(extra, sizeof(extra), " table_writes=%lld", g_spu_rope_writes);
        }
        fpga_log_line(true, "SPU_OPS", true,
                      "mode=%s calls=%lld us=%lld us_per_call=%.2f in_bytes=%lld out_bytes=%lld read_us=%lld "
                      "zdma_reads=%lld mmio_reads=%lld%s",
                      spu_mode_name((uint8_t) (SPU_MODE_RMSNORM_MUL + m)), st.calls, st.us,
                      st.calls > 0 ? (double) st.us / (double) st.calls : 0.0, st.in_bytes, st.out_bytes, st.read_us,
                      st.zdma_reads, st.mmio_reads, extra);
    }
    fpga_log_line(true, "SPU_OPS", true, "total_calls=%lld decode_calls=%lld calls_per_decode_token=%.1f errors=%lld",
                  total, g_spu_decode_calls,
                  decode_tokens > 0 ? (double) g_spu_decode_calls / (double) decode_tokens : 0.0, g_spu_errors);
    if (g_spu_hold_enabled) {
        fpga_log_line(true, "SPU_HOLD", true, "held=%lld bad=%lld dropped=%lld", g_spu_hold_ops, g_spu_hold_bad,
                      g_spu_hold_dropped);
    }
    if (spu_env().verify != 0) {
        for (int m = 0; m < SPU_VERIFY_COUNT; ++m) {
            fpga_log_line(true, "SPU_VERIFY", true, "op=%s compared=%lld mismatches=%lld",
                          spu_mode_name((uint8_t) (SPU_MODE_RMSNORM_MUL + m)), g_spu_verify[m].compared,
                          g_spu_verify[m].mismatches);
        }
    }
}
// ===== TASK P1 SPU end =====

int fpga_init(void) {
    pthread_mutex_lock(&g_mutex);
    const bool dma_mapped = dma_is_mapped();
    const bool vpu_mapped = vpu_is_mapped();
    const bool ddr_mapped = ddr_is_mapped();
    const bool all_mapped = dma_mapped && vpu_mapped && ddr_mapped;
    const bool any_mapped = dma_mapped || vpu_mapped || ddr_mapped;

    // Init may run twice (main.cpp and ggml-cpu); re-entry after success is a no-op.
    if (g_fpga_init_complete) {
        if (!all_mapped) {
            fpga_fatal(
                "FPGA_INIT_REENTRY_PARTIAL_FAIL init_complete=1 dma_mapped=%d vpu_mapped=%d ddr_mapped=%d "
                "action=fail_closed_no_config_mmio_dma_map_change",
                dma_mapped ? 1 : 0, vpu_mapped ? 1 : 0, ddr_mapped ? 1 : 0);
        }
        pthread_mutex_unlock(&g_mutex);
        return 0;
    }
    if (any_mapped) {
        fpga_fatal(
            "FPGA_INIT_REENTRY_PARTIAL_FAIL init_complete=0 dma_mapped=%d vpu_mapped=%d ddr_mapped=%d "
            "action=fail_closed_no_config_mmio_dma_map_change",
            dma_mapped ? 1 : 0, vpu_mapped ? 1 : 0, ddr_mapped ? 1 : 0);
    }
    fpga_report_ignored_env();
    if (!fpga_dma_profile_configure()) {
        fpga_fatal("Invalid FPGA DMA profiling policy; initialization stopped before hardware mapping");
    }
    fpga_host_offload_configure();
    // This checks the host-only P2 PARAM packing contract before any UIO
    // mapping of DDR, VPU, or ZDMA can be attempted.
    if (!fpga_p2_scale_layout_self_test()) {
        fpga_fatal("P2 scale layout self-test failed before hardware mapping; refusing FPGA initialization");
    }
    g_p2_init_requested = true;
    g_committed_stream_mode = -1;
    g_p2_pack_dma_pipeline_enabled = false;
    g_p2_act_bank_reused_jobs = 0;
    g_p2_act_bank_avoided_bytes = 0;
    fpga_token_timing_reset();
    g_summary_detail_decode_tokens = 0;
    g_summary_detail_after_error = false;
    g_fpga_perf_decode = {};
    fpga_ip_timer_reset();
    g_p2_pack_workers_active = 1;
    g_p2_pack_parallel_jobs = 0;
    g_p2_pack_parallel_bytes = 0;
    g_p2_pack_serial_threshold_skips = 0;
    g_p2_pack_main_us = 0;
    g_p2_pack_helper_service_us = 0;
    g_p2_pack_caller_wait_us = 0;
    g_p2_pack_fused_jobs = 0;
    g_p2_pack_fused_us = 0;
    g_p2_pack_fused_scale_entries = 0;
    g_p2_pack_dma_pipeline_eligible_jobs = 0;
    g_p2_pack_dma_pipeline_consumed_jobs = 0;
    g_p2_pack_dma_pipeline_helper_us = 0;
    g_p2_pack_dma_pipeline_helper_wait_us = 0;
    g_p2_pack_dma_pipeline_rejected_jobs = 0;
    g_p2_pack_dma_pipeline_helper_publication_lead_us = 0;
    g_p2_pack_dma_pipeline_helper_early_completions = 0;
    g_pack_detail.fill(0);
    g_pack_detail_snapshot.fill(0);
    g_pack_detail_decode.fill(0);

    // Board-qualified production policy: P2 residency is always requested.
    g_p2_weight_residency_requested = true;
    g_p2_weight_residency_enabled   = false;
    g_p2_resident_tiles.fill({});
    g_p2_residency_index.fill(P2_WEIGHT_RESIDENCY_NO_SLOT);
    g_p2_resident_tile_count = 0;
    g_p2_residency_next_slot = 0;
    g_p2_residency_next_off = WEIGHT_CACHE_BASE;
    g_p2_residency_scanned.clear();
    g_p2_residency_build_stopped = false;
    g_p2_residency_marked_end = WEIGHT_CACHE_BASE;
    g_p2_residency_graph_builds_start = 0;
    g_p2_residency_graph_build_us_start = 0;
    g_p2_residency_decode_builds = 0;
    g_p2_residency_decode_build_us = 0;
    g_p2_residency_builds = 0;
    g_p2_residency_hits = 0;
    g_p2_residency_misses = 0;
    g_p2_residency_build_failures = 0;
    g_p2_residency_logical_bytes = 0;
    g_p2_residency_miss_alignment = 0;
    g_p2_residency_miss_shape = 0;
    g_p2_residency_miss_collision = 0;
    g_p2_residency_miss_poison = 0;
    g_p2_residency_miss_stale = 0;
    g_p2_residency_miss_mismatch = 0;
    g_p2_residency_miss_capacity = 0;
    g_p2_residency_miss_quiescence = 0;
    g_p2_residency_miss_range = 0;
    g_p2_residency_miss_verify = 0;
    g_p2_residency_probe_count = 0;
    g_p2_residency_probe_exhausted = 0;
    g_p2_residency_host_metadata_hits = 0;
    g_p2_residency_host_metadata_invalidations = 0;
    g_p2_residency_build_us = 0;
    g_p2_residency_select_us = 0;
    g_p2_residency_metadata_validate_us = 0;
    g_p2_residency_resident_param_us = 0;
    g_p2_residency_direct_weight_pack_us = 0;
    g_p2_residency_direct_weight_pack_bytes = 0;
    g_p2_residency_avoided_cpu_pack_bytes = 0;
    if (g_p2_weight_residency_requested) {
        if (++g_p2_weight_residency_epoch == 0U) {
            fpga_fatal("P2 residency epoch exhausted; refusing identity reuse");
        }
    }
    fpga_log_set_flush_every(g_log_flush_every);
    if (!configure_ddr_mapping_policy()) {
        fpga_fatal("DDR cache/mapping policy is invalid; refusing FPGA initialization");
    }
    if (!map_registers_dma_ddr()) {
        fpga_fatal("ZDMA DDR-to-IP FPGA init failed; refusing CPU fallback");
    }
    if (g_p2_init_requested && g_ddr_mapping_kind != fpga_mapping_kind::UIO_PHYSICAL) {
        fpga_fatal(
            "P2 requires a verified physical UIO ddr_high mapping; map_kind=%s. "
            "No ZDMA initialization or data-plane transfer was issued",
            fpga_mapping_kind_name(g_ddr_mapping_kind));
    }
#if defined(__aarch64__)
    if ((reinterpret_cast<uintptr_t>(ddr_ptr(SPU_OUT_BASE, 16U)) & 15U) != 0U) {
        fpga_fatal("P2 result ldp requires 16-byte aligned SPU_OUT mapping");
    }
#endif
    if (g_p2_init_requested && !p2_zdma_preinit_passive_gate()) {
        fpga_fatal(
            "P2 pre-init ZDMA ownership gate failed; CTRL2.EN was set or passive registers were unavailable. No ZDMA "
            "initialization write was issued");
    }
    fpga_ps_set_hpm_width();
    if (!fpga_dma_init()) {
        fpga_fatal("ZDMA init failed; refusing CPU fallback");
    }
#if defined(__aarch64__)
    {
        const size_t probe_bytes = P2_PIPELINE_WEIGHT_SLOT_BYTES;
        volatile uint8_t * probe = reinterpret_cast<volatile uint8_t *>(ddr_ptr(WEIGHT_BASE, probe_bytes));
        const double st16 = fpga_mem_probe_gbps(probe, probe_bytes, 0);
        const double st32 = fpga_mem_probe_gbps(probe, probe_bytes, 1);
        const double st64 = fpga_mem_probe_gbps(probe, probe_bytes, 2);
        const double ld16 = fpga_mem_probe_gbps(probe, probe_bytes, 3);
        const double ld32 = fpga_mem_probe_gbps(probe, probe_bytes, 4);
        const double ld64 = fpga_mem_probe_gbps(probe, probe_bytes, 5);
        fpga_log_line(true, "HOST_MEM_PROBE", true,
            "region=weight_slot0 bytes=%zu reps=4 st16_gbps=%.3f st32_gbps=%.3f st64_gbps=%.3f "
            "ld16_gbps=%.3f ld32_gbps=%.3f ld64_gbps=%.3f",
            probe_bytes, st16, st32, st64, ld16, ld32, ld64);
    }
#endif

    g_fpga_start_us                  = now_us();
    g_cleanup_done                   = false;

    const uint32_t limits     = vpu_rd32(REG_LIMITS);
    const uint32_t caps       = vpu_rd32(REG_CAPS);
    const uint32_t spu_caps   = vpu_rd32(REG_SPU_CAPS);
    g_stream_protocol_version = vpu_rd32(REG_STREAM_PROTOCOL_VERSION);
    g_bitstream_id            = vpu_rd32(REG_BITSTREAM_ID);
    g_p2_stream_abi_signature = vpu_rd32(REG_P2_STREAM_ABI);
    const uint32_t p3_sig = vpu_rd32(REG_P3_SPLIT_SCALE_ABI);
    const uint32_t p3_mode = vpu_rd32(REG_STREAM_MODE);
    const uint32_t p3_status = vpu_rd32(REG_P3_STREAM_STATUS);
    const uint32_t p3_reject = vpu_rd32(REG_P3_REJECT_COUNT);
    fpga_log_line(true, "P3_PROBE", true,
                  "p3_sig=0x%08x stream_mode=0x%08x p3_status=0x%08x p3_reject=0x%08x",
                  p3_sig, p3_mode, p3_status, p3_reject);
    fpga_p3_split_scale_configure();
    if (p3_sig != P3_SPLIT_SCALE_ABI_ID) {
        fpga_fatal("P3 split-scale ABI mismatch sig=0x%08x expected=0x%08x", p3_sig, P3_SPLIT_SCALE_ABI_ID);
    }
    g_spu_stream_status       = vpu_rd32(REG_SPU_STREAM_STATUS);
    g_spu_word_capacity       = (spu_caps >> 16) & 0xFFFFU;
    fpga_env_info_log();
    fpga_spu_ops_init(spu_caps);
    const int limit_rows  = (int) (limits & 0xFFFFU);
    const int limit_beats = (int) ((limits >> 16) & 0xFFFFU);
    if (limit_rows > 0 && limit_rows <= VPU_DEFAULT_ROWS) {
        g_vpu_max_rows = limit_rows;
    }
    if (limit_beats > 0 && limit_beats <= VPU_DEFAULT_BEATS) {
        g_vpu_max_beats = limit_beats;
    }

    const bool caps_valid = caps != 0U && caps != 0xFFFFFFFFU;
    if (caps_valid && ((caps & VPU_CAP_PACKED_Q8) != 0U)) {
        const bool pair_interleaved_weight_layout = (caps & VPU_CAP_COMPACT_WEIGHT_LAYOUT) != 0U;
        const int  cap_blocks            = (int) ((caps >> 8) & 0xFFU);
        const int  cap_result_words      = (int) ((caps >> 16) & 0xFFFFU);
        if (pair_interleaved_weight_layout && cap_blocks > 0 && cap_result_words > 0) {
            g_packed_q8_supported    = 1;
            g_packed_q8_max_blocks   = std::min(cap_blocks, g_vpu_max_beats / VPU_BLOCK_BEATS);
            g_packed_q8_result_words = cap_result_words;
        } else if (!pair_interleaved_weight_layout) {
            LOGE(
                "REG_CAPS=0x%08x exposes packed_q8 without protocol-2/VPU2 pair-interleaved padded WEIGHT layout",
                caps);
        }
    }
    if (!caps_valid) {
        fpga_fatal("REG_CAPS=0x%08x is invalid; refusing legacy capability assumptions", caps);
    }
    const bool bitstream_id_compatible        = g_bitstream_id == FPGA_EXPECTED_BITSTREAM_ID;
    const bool stream_protocol_compatible     = g_stream_protocol_version == FPGA_REQUIRED_STREAM_PROTOCOL_VERSION;
    const bool p2_abi_compatible              = g_p2_stream_abi_signature == FPGA_REQUIRED_P2_STREAM_ABI;
    const bool fpga_identity_compatible            = bitstream_id_compatible && stream_protocol_compatible && p2_abi_compatible;
    if (!fpga_identity_compatible) {
        fpga_fatal(
            "FPGA ABI v3 admission failed bitstream_id=0x%08x expected_id=0x%08x id_ok=%d stream_protocol=0x%08x "
            "required_protocol=%u protocol_ok=%d p2_abi=0x%08x required_p2_abi=0x%08x abi_ok=%d; refusing all "
            "self-test and GEMV launches without CPU fallback",
            g_bitstream_id, FPGA_EXPECTED_BITSTREAM_ID, bitstream_id_compatible ? 1 : 0, g_stream_protocol_version,
            FPGA_REQUIRED_STREAM_PROTOCOL_VERSION, stream_protocol_compatible ? 1 : 0, g_p2_stream_abi_signature,
            FPGA_REQUIRED_P2_STREAM_ABI, p2_abi_compatible ? 1 : 0);
    }
    if (g_runtime_max_rows > 0 && g_runtime_max_rows < g_vpu_max_rows) {
        g_vpu_max_rows = g_runtime_max_rows;
    }
    g_packed_q8_result_words =
        (g_vpu_max_rows * g_packed_q8_max_blocks + VPU_RESULT_PACK_LANES - 1) / VPU_RESULT_PACK_LANES;
    g_vpu_pingpong_supported                = caps_valid && ((caps & VPU_CAP_PINGPONG_BANKS) != 0U);
    g_vpu_descriptor_supported              = caps_valid && ((caps & VPU_CAP_JOB_DESCRIPTOR) != 0U);
    const bool spu_caps_valid               = spu_caps != 0U && spu_caps != 0xFFFFFFFFU;
    const bool vpu_p2_two_row_transport_cap = caps_valid && ((caps & VPU_CAP_P2_TWO_ROW_TRANSPORT) != 0U);
    // Every job programs VPU_MODE_P2_TWO_ROW because VPU2 consumes the
    // pair-interleaved padded WEIGHT ABI.
    if (!vpu_p2_two_row_transport_cap) {
        fpga_fatal(
            "REG_CAPS=0x%08x lacks VPU_CAP_P2_TWO_ROW_TRANSPORT; refusing every raw/P2 self-test and GEMV before "
            "VPU_MODE_P2_TWO_ROW can be configured",
            caps);
    }
    const bool spu_q8_scale_pair_stream_cap =
        spu_caps_valid && ((spu_caps & SPU_CAP_VPU_Q8_SCALE_PAIR_STREAM) != 0U);
    const bool p2_two_row_transport_compatible = vpu_p2_two_row_transport_cap && spu_q8_scale_pair_stream_cap;
    const bool pl_scale_requested           = g_p2_init_requested;
    const bool spu_stream_quiescent         = (g_spu_stream_status & SPU_STREAM_STATUS_QUIESCENT) != 0U;
    const bool spu_word_capacity_compatible = g_spu_word_capacity >= P2_REQUIRED_SPU_WORD_CAPACITY;
    const bool p2_admission_compatible = p2_abi_compatible && spu_stream_quiescent && spu_word_capacity_compatible &&
                                          p2_two_row_transport_compatible;
    g_spu_q8_scale_stream_supported =
        caps_valid && spu_caps_valid && g_vpu_pingpong_supported && g_vpu_descriptor_supported &&
        bitstream_id_compatible && (g_stream_protocol_version == FPGA_REQUIRED_STREAM_PROTOCOL_VERSION) &&
        ((caps & VPU_CAP_SPU_RAW_STREAM) != 0U) && ((caps & VPU_CAP_SPU_Q8_SCALE_STREAM) != 0U) &&
        ((spu_caps & SPU_CAP_VPU_RAW_STREAM) != 0U) && ((spu_caps & SPU_CAP_VPU_Q8_SCALE_STREAM) != 0U) &&
        p2_admission_compatible && pl_scale_requested;
    if (!g_spu_q8_scale_stream_supported || !g_vpu_pingpong_supported) {
        fpga_fatal(
            "Required P2 admission or stream/descriptors/protocol are incompatible: "
            "caps=0x%08x spu_caps=0x%08x protocol=0x%08x required_protocol=%u p2_abi=0x%08x required_p2_abi=0x%08x "
            "stream_status=0x%08x required_quiescent=0x%08x spu_words=%u required_words=%u "
            "vpu_two_row_transport_cap=%d spu_q8_scale_pair_stream_cap=%d two_row_transport_ok=%d",
            caps, spu_caps, g_stream_protocol_version, FPGA_REQUIRED_STREAM_PROTOCOL_VERSION, g_p2_stream_abi_signature,
            FPGA_REQUIRED_P2_STREAM_ABI, g_spu_stream_status, SPU_STREAM_STATUS_QUIESCENT, g_spu_word_capacity,
            P2_REQUIRED_SPU_WORD_CAPACITY, vpu_p2_two_row_transport_cap ? 1 : 0,
            spu_q8_scale_pair_stream_cap ? 1 : 0, p2_two_row_transport_compatible ? 1 : 0);
    }
    fpga_spu_mmio_bench();
    fpga_p3_scratch_mmio_self_test();
    fpga_dma_chain_self_test();

    // P2 requires the admitted descriptor/bank scheduler.
    g_pingpong_scheduler_enabled = g_p2_init_requested && g_vpu_pingpong_supported && g_vpu_descriptor_supported &&
                                   fpga_identity_compatible && p2_admission_compatible;
    if (g_p2_weight_residency_requested) {
        const size_t expected_map = (size_t) WEIGHT_CACHE_BASE +
                                    (size_t) g_p2_weight_residency_budget_mb * 1024U * 1024U;
        const bool residency_mapping_fits = g_ddr_map_size == expected_map;
        const bool residency_admitted = g_p2_init_requested && fpga_identity_compatible && p2_admission_compatible &&
                                        g_spu_q8_scale_stream_supported &&
                                        g_ddr_mapping_kind == fpga_mapping_kind::UIO_PHYSICAL &&
                                        residency_mapping_fits && g_ddr_advertised_size >= expected_map;
        if (!residency_admitted) {
            fpga_fatal(
                "P2 residency admission failed requested=1 map_kind=%s map_size=0x%zx expected_map=0x%zx "
                "advertised=0x%zx raw_abi=%d p2_abi=%d stream=%d; refusing cache selection or CPU fallback",
                fpga_mapping_kind_name(g_ddr_mapping_kind), g_ddr_map_size, expected_map, g_ddr_advertised_size,
                fpga_identity_compatible ? 1 : 0, p2_admission_compatible ? 1 : 0,
                g_spu_q8_scale_stream_supported ? 1 : 0);
        }
        g_p2_weight_residency_enabled = true;
    }
    if (g_p2_init_requested && !g_pingpong_scheduler_enabled) {
        fpga_fatal(
            "P2 default ping-pong scheduler requires compatible bank/descriptor/identity/stream admission; "
            "caps=0x%08x spu_caps=0x%08x protocol=0x%08x p2_abi=0x%08x stream_status=0x%08x "
            "vpu_two_row_transport_cap=%d spu_q8_scale_pair_stream_cap=%d two_row_transport_ok=%d",
            caps, spu_caps, g_stream_protocol_version, g_p2_stream_abi_signature, g_spu_stream_status,
            vpu_p2_two_row_transport_cap ? 1 : 0, spu_q8_scale_pair_stream_cap ? 1 : 0,
            p2_two_row_transport_compatible ? 1 : 0);
    }
    if (!(g_pingpong_scheduler_enabled && g_spu_q8_scale_stream_supported)) {
        fpga_fatal("P2 pack DMA pipeline requires admitted ping-pong and the P2 scale stream");
    }
    // Establish and read back P2 mode 0 before any self-test or model transfer.
    fpga_stream_mode_report_t baseline_stream_report;
    if (!fpga_enforce_p2_stream_mode("P2 route baseline", &baseline_stream_report)) {
        fpga_fatal("stream mode-0 baseline was not quiescent/readable; refusing P2 data-plane traffic");
    }
    fpga_log_section("Thông tin chung");
    LOGI(
        "MANIFEST\n"
        "Thông tin bản build\n"
        "  Phiên bản host = %s | Bản build host = \"%s %s\"\n"
        "Phần cứng\n"
        "  Phiên bản giao thức stream = %u | Mã bitstream = 0x%08x | ABI P2 = 0x%08x | Dải địa chỉ vật lý DDR = [0x%llx,0x%llx)\n"
        "  Kích thước ánh xạ DDR = 0x%zx | Nguồn ánh xạ DMA = %s | Nguồn ánh xạ VPU = %s | Nguồn ánh xạ DDR = %s\n"
        "Cấu hình thực thi\n"
        "  Số byte mỗi descriptor ZDMA = %zu | Số hàng = %d | Chế độ ping pong = %d",
        FPGA_HOST_TRACE_VERSION, __DATE__, __TIME__, g_stream_protocol_version, g_bitstream_id,
        g_p2_stream_abi_signature, (unsigned long long) DDR_BASE_PHYS,
        (unsigned long long) DDR_END_EXCLUSIVE, g_ddr_map_size, g_dma_map_source.c_str(), g_vpu_map_source.c_str(),
        g_ddr_map_source.c_str(), g_zdma_max_transfer_bytes, g_runtime_max_rows,
        g_pingpong_scheduler_enabled ? 1 : 0);
    if (baseline_stream_report.recorded) {
        LOGI("P2 STREAM MODE PASS\n  Ngữ cảnh = Nhánh P2 cơ sở | Chế độ = 0 | Trạng thái stream = 0x%08x",
             baseline_stream_report.status);
    }
    if (!g_packed_q8_supported) {
        fpga_fatal("REG_CAPS=0x%08x does not expose packed_q8 capability; refusing CPU fallback", caps);
    }
    if (!fpga_weight_layout_host_self_test()) {
        fpga_fatal("P2 pair-interleaved padded WEIGHT host self-test failed; refusing all launches");
    }
    if (!fpga_dual_weight_layout_self_test()) {
        fpga_fatal("dual weight split layout self-test failed");
    }
    fpga_dma_profile_log_config();
    fpga_dual_weight_init();
    fpga_bandwidth_start();
    fpga_dual_weight_capture_base();
    fpga_early_load_init();
    // The first bounded P2 tile owns all VPU-to-SPU data-plane traffic.

    // Helpers start after all checks pass; a creation failure unmaps and aborts.
    if (!fpga_p2_pack_worker_start()) {
        pthread_mutex_unlock(&g_mutex);
        fpga_cleanup();
        fpga_fatal(
            "P2 could not create its first persistent WEIGHT-pack helper; mappings were torn down "
            "before ready and no DMA/IP job was started");
    }
    if (!fpga_p2_pack_worker_start(1)) {
        pthread_mutex_unlock(&g_mutex);
        fpga_cleanup();
        fpga_fatal("P2 could not create the second WEIGHT-pack helper; mappings were torn down before ready and no DMA/IP job was started");
    }
    if (!fpga_p2_pack_worker_start(2)) {
        pthread_mutex_unlock(&g_mutex);
        fpga_cleanup();
        fpga_fatal("P2 could not create the third WEIGHT-pack helper; mappings were torn down before ready and no DMA/IP job was started");
    }
    g_p2_pack_workers_active = 2;
    // The pipeline submits to these already-created helpers during admission.
    // Publish the route only after they exist.
    if (!g_p2_pack_workers[0].created || !g_p2_pack_workers[1].created || !g_p2_pack_workers[2].created) {
        pthread_mutex_unlock(&g_mutex);
        fpga_cleanup();
        fpga_fatal("P2 pack DMA pipeline requested but the persistent WEIGHT-pack helpers were not admitted; "
                   "no pipeline tile was started");
    }
    g_p2_pack_dma_pipeline_enabled = true;

    g_fpga_init_complete = true;
    pthread_mutex_unlock(&g_mutex);
    return 0;
}

void fpga_cleanup(void) {
    pthread_mutex_lock(&g_mutex);
    if (g_cleanup_done) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    g_cleanup_done = true;
    fpga_log_line(true, "P2_ACT_BANK_REUSE", true,
                  "reused_jobs=%llu avoided_bytes=%llu held_jobs=%lld",
                  (unsigned long long) g_p2_act_bank_reused_jobs,
                  (unsigned long long) g_p2_act_bank_avoided_bytes, g_act_held_jobs);
    LOGPROOF(
        "Bắt đầu dọn dẹp tài nguyên\n"
        "  Thời điểm trong vòng đời = trước khi giải phóng backend | DDR đã ánh xạ = %d | VPU đã ánh xạ = %d | DMA đã ánh xạ = %d",
        ddr_is_mapped() ? 1 : 0, vpu_is_mapped() ? 1 : 0, dma_is_mapped() ? 1 : 0);
    if (g_token_timing.active) {
        fpga_token_timing_emit_final(monotonic_now_us());
    }
    fpga_log_section("Dọn dẹp tài nguyên và số liệu tổng kết cuối cùng");
    fpga_dma_profile_finish();

    // There is no safe ZDMA abort, so wait for hardware to clear CTRL2.EN before unmapping.
    if (dma_is_mapped() && !zdma_wait_channel_disabled("cleanup", "before_unmap")) {
        pthread_mutex_unlock(&g_mutex);
        fpga_fatal(
            "ZDMA EN remained set during cleanup; descriptors, DDR/VPU/DMA mappings were "
            "intentionally left owned by the process. No undocumented reset/abort write was issued");
    }

    // Helpers may hold DDR pointers: join them before unmapping (mappings stay if join fails).
    if (!fpga_p2_pack_worker_stop(2) || !fpga_p2_pack_worker_stop(1) || !fpga_p2_pack_worker_stop()) {
        pthread_mutex_unlock(&g_mutex);
        fpga_fatal(
            "P2 WEIGHT-pack helper did not stop cleanly during cleanup; DDR/VPU/DMA mappings were intentionally "
            "left owned by the process and no unmap was issued");
    }

    fpga_early_load_close();

    // Dual weight port: drain channel 1, latch the counters while the VPU is still mapped, then release it.
    if (g_dma1) {
        const long long d0 = now_us();
        while ((g_dma1->ZDMA_CH_CTRL2 & ZDMA_CTRL2_EN) != 0U) {
            if (now_us() - d0 > g_dma_timeout_us) {
                LOGE("ZDMA ch1 EN remained set during cleanup ctrl2=0x%08x", g_dma1->ZDMA_CH_CTRL2);
                break;
            }
            sched_yield();
        }
    }
    if (g_dual_weight_enabled) {
        fpga_dual_weight_read_counters(g_dual_hw_final);
        g_dual_was_enabled = true;
    }
    fpga_dual_weight_close_dma1();
    g_dual_weight_enabled = false;
    fpga_q8_pack_set_split_pairs(false);

    if (g_ddr_map_base && g_ddr_map_base != MAP_FAILED) {
        munmap(g_ddr_map_base, g_ddr_map_size);
    }
    g_ddr_map_base = nullptr;
    g_ddr          = nullptr;

    if (g_vpu_map_base && g_vpu_map_base != MAP_FAILED) {
        munmap(g_vpu_map_base, g_vpu_map_size);
    }
    g_vpu_map_base = nullptr;
    g_vpu          = nullptr;

    if (g_dma_map_base && g_dma_map_base != MAP_FAILED) {
        munmap(g_dma_map_base, g_dma_map_size);
    }
    g_dma_map_base = nullptr;
    g_dma          = nullptr;

    if (g_ddr_lock_fd >= 0) {
        close(g_ddr_lock_fd);
        g_ddr_lock_fd = -1;
    }

    g_committed_stream_mode = -1;
    g_fpga_init_complete = false;

    const long long elapsed_us         = g_fpga_start_us > 0 ? now_us() - g_fpga_start_us : 0;
    const long long hook_calls         = g_matmul_hook_calls.load(std::memory_order_relaxed);
    const long long q8_candidates      = g_q8_candidate_calls.load(std::memory_order_relaxed);
    const long long q8_intentional_cpu = g_q8_intentional_cpu_bypass_calls.load(std::memory_order_relaxed);
    const long long q8_unavailable_cpu = g_q8_unavailable_cpu_fallback_calls.load(std::memory_order_relaxed);
    const long long q8_expected_fpga   = q8_candidates >= q8_intentional_cpu + q8_unavailable_cpu ?
                                             q8_candidates - q8_intentional_cpu - q8_unavailable_cpu :
                                             -1;
    const bool      q8_coverage_complete =
        q8_expected_fpga >= 0 && q8_unavailable_cpu == 0 && g_fpga_count == q8_expected_fpga;
    const char * fpga_block_gemv_mode = q8_candidates == 0 ? "not_applicable" :
                                      q8_coverage_complete ? "active" : "incomplete";
    const uint64_t p2_residency_budget_bytes = g_p2_weight_residency_budget_mb > 0 ?
                                                  (uint64_t) g_p2_weight_residency_budget_mb * 1024ULL * 1024ULL :
                                                  0ULL;
    const uint64_t p2_residency_allocated_bytes =
        g_p2_residency_next_off >= WEIGHT_CACHE_BASE ? (uint64_t) g_p2_residency_next_off - WEIGHT_CACHE_BASE : 0ULL;
    const uint64_t p2_residency_remaining_bytes = p2_residency_allocated_bytes <= p2_residency_budget_bytes ?
                                                     p2_residency_budget_bytes - p2_residency_allocated_bytes :
                                                     0ULL;
    const double p2_direct_weight_pack_gb_s =
        g_p2_residency_direct_weight_pack_us > 0 ?
            (double) g_p2_residency_direct_weight_pack_bytes /
                ((double) g_p2_residency_direct_weight_pack_us * 1000.0) :
            0.0;
    LOGPROOF(
        "FPGA GEMV COVERAGE\n"
        "  Số lần gọi hook = %lld | Số ứng viên Q8 = %lld | Số phép Q8 dự kiến chạy FPGA = %lld\n"
        "  Số phép Q8 phần cứng đã hoàn tất = %lld | Số phép Q8 chủ động chuyển sang CPU = %lld\n"
        "  Số phép Q8 fallback về CPU do FPGA không khả dụng = %lld | Kết luận định tuyến = %s | Trạng thái block GEMV FPGA = %s",
        hook_calls, q8_candidates, q8_expected_fpga, g_fpga_count, q8_intentional_cpu, q8_unavailable_cpu,
        q8_coverage_complete ? "đầy đủ" : "chưa đầy đủ",
        strcmp(fpga_block_gemv_mode, "active") == 0 ? "đang hoạt động" :
        strcmp(fpga_block_gemv_mode, "not_applicable") == 0 ? "không áp dụng" : "chưa đầy đủ");
    LOGPROOF(
        "P2 PACK SUMMARY\n"
        "  Số worker hoạt động = %d | Helper đã dừng = %d | Ngưỡng byte tối thiểu để xử lý song song = %zu\n"
        "  Số công việc song song = %lld | Số byte xử lý song song = %llu | Số lần bỏ qua xử lý song song do ngưỡng = %lld\n"
        "  Thời gian đóng gói trên luồng chính(us) = %lld | Thời gian phục vụ của helper(us) = %lld\n"
        "  Thời gian chờ của luồng gọi(us) = %lld | Số công việc hợp nhất = %lld | Thời gian xử lý hợp nhất(us) = %lld\n"
        "  Số mục scale hợp nhất = %lld | Đóng gói trực tiếp hợp nhất có bao gồm scale = 1\n"
        "  Đã bật DMA pipeline = %d\n"
        "  Số công việc đủ điều kiện DMA pipeline = %lld | Số công việc đã xử lý trong DMA pipeline = %lld\n"
        "  Thời gian helper trong DMA pipeline(us) = %lld | Số công việc DMA pipeline bị từ chối = %lld\n"
        "  Thời gian chờ helper trong DMA pipeline(us) = %lld | Thời gian helper công bố trước trong DMA pipeline(us) = %lld\n"
        "  Số lần helper hoàn tất sớm trong DMA pipeline = %lld",
        g_p2_pack_workers_active, g_p2_pack_workers[0].created ? 0 : 1,
        FPGA_P2_PACK_PARALLEL_MIN_BYTES, g_p2_pack_parallel_jobs, (unsigned long long) g_p2_pack_parallel_bytes,
        g_p2_pack_serial_threshold_skips, g_p2_pack_main_us, g_p2_pack_helper_service_us, g_p2_pack_caller_wait_us,
        g_p2_pack_fused_jobs, g_p2_pack_fused_us, g_p2_pack_fused_scale_entries,
        g_p2_pack_dma_pipeline_enabled ? 1 : 0,
        g_p2_pack_dma_pipeline_eligible_jobs, g_p2_pack_dma_pipeline_consumed_jobs,
        g_p2_pack_dma_pipeline_helper_us, g_p2_pack_dma_pipeline_rejected_jobs,
        g_p2_pack_dma_pipeline_helper_wait_us,
        g_p2_pack_dma_pipeline_helper_publication_lead_us, g_p2_pack_dma_pipeline_helper_early_completions);
    fpga_log_line(true, "P2_PACK_OFFLOAD", true,
        "jobs=%lld helper0_us=%lld helper1_us=%lld helper0_bytes=%llu helper1_bytes=%llu finalize_wait_us=%lld store=%s result_read=%s helper2_us=%lld helper2_bytes=%llu",
        g_p2_pack_offload_jobs,
        g_p2_pack_offload_helper_us[0], g_p2_pack_offload_helper_us[1],
        (unsigned long long) g_p2_pack_offload_helper_bytes[0], (unsigned long long) g_p2_pack_offload_helper_bytes[1],
        g_p2_pack_offload_finalize_wait_us, k_fpga_pair_mem_ops ? "stp128" : "u64",
        k_fpga_pair_mem_ops ? "ldpq" : "ldr64x2", g_p2_pack_offload_helper_us[2],
        (unsigned long long) g_p2_pack_offload_helper_bytes[2]);
    fpga_log_line(true, "P2_WEIGHT_PREFETCH", true,
        "jobs=%lld consumed=%lld bytes=%llu dma_us=%lld skip_geometry=%lld restarts=%lld hook_reads=%lld late_reads=%lld partial_reads=%lld",
        g_p2_weight_prefetch_jobs, g_p2_weight_prefetch_consumed,
        (unsigned long long) g_p2_weight_prefetch_bytes, g_p2_weight_prefetch_dma_us,
        g_p2_weight_prefetch_skip_geometry, g_p2_weight_prefetch_restarts,
        g_p2_weight_prefetch_hook_reads, g_p2_weight_prefetch_late_reads,
        g_p2_weight_prefetch_partial_reads);
    fpga_log_line(true, "ZDMA_CHAIN", true,
        "chains=%lld segments=%lld scale_prefetched=%lld scale_consumed=%lld bytes=%llu total_byte_errors=%lld",
        g_zdma_chain_jobs, g_zdma_chain_segments, g_zdma_chain_scale_prefetched, g_zdma_chain_scale_consumed,
        (unsigned long long) g_zdma_chain_bytes, g_zdma_chain_total_byte_errors);
    {
        // Counters were latched in cleanup before the VPU unmap; no register is read here.
        uint32_t hw_delta[4] = {};
        if (g_dual_was_enabled) {
            for (int i = 0; i < 4; ++i) {
                hw_delta[i] = g_dual_hw_final[i] - g_dual_hw_base[i];
            }
        }
        const bool on = g_dual_was_enabled;
        fpga_log_line(true, "DUAL_WEIGHT", true,
            "enabled=%d transfers=%lld even_bytes=%llu odd_bytes=%llu hw_p1_even=%u host_p1_even=%u hw_p2=%u "
            "host_p2=%u p2_rejects=%u collisions=%u ch1_tail_us=%lld",
            on ? 1 : 0, on ? g_dual_transfers : 0LL, on ? (unsigned long long) g_dual_even_bytes : 0ULL,
            on ? (unsigned long long) g_dual_odd_bytes : 0ULL, hw_delta[0],
            on ? (uint32_t) (g_dual_even_bytes / 16U) : 0U, hw_delta[1],
            on ? (uint32_t) (g_dual_odd_bytes / 16U) : 0U, hw_delta[2], hw_delta[3],
            on ? g_dual_ch1_tail_us : 0LL);
    }
    fpga_ip_timer_log();
    fpga_early_log("EARLY_LOAD_TOTAL", "", g_early_total, g_early_was_enabled, true);
    fpga_log_line(true, "VOCAB_TAIL", true, "decode_tokens=%lld total_us=%lld avg_us=%lld", g_vocab_tail_tokens,
                  g_vocab_tail_us, g_vocab_tail_tokens > 0 ? g_vocab_tail_us / g_vocab_tail_tokens : 0LL);
    {
        // TASK P0: decode op profile kept by ggml-cpu.c; prints nothing unless FPGA_OP_PROFILE=1.
        fpga_op_profile_bucket buckets[FPGA_OP_PROFILE_MAX_BUCKETS];
        int64_t                graphs   = 0;
        int64_t                total_ns = 0;
        const int n = fpga_op_profile_get(buckets, FPGA_OP_PROFILE_MAX_BUCKETS, &graphs, &total_ns);
        for (int i = 0; i < n; ++i) {
            if (buckets[i].calls > 0) {
                fpga_log_line(true, "OP_PROFILE", true, "op=%s calls=%lld total_us=%lld us_per_token=%.1f",
                              buckets[i].name, (long long) buckets[i].calls, (long long) (buckets[i].total_ns / 1000),
                              graphs > 0 ? (double) buckets[i].total_ns / 1000.0 / (double) graphs : 0.0);
            }
        }
        if (n >= 0) {
            fpga_log_line(true, "OP_PROFILE", true, "decode_graphs=%lld graph_total_us_per_token=%.1f",
                          (long long) graphs, graphs > 0 ? (double) total_ns / 1000.0 / (double) graphs : 0.0);
        }
    }
    fpga_spu_ops_log(g_fpga_perf_decode.decode_tokens);
    long long helper_spin_takes = 0, helper_sleep_takes = 0;
    for (int i = 0; i < 3; ++i) {
        helper_spin_takes  += g_p2_pack_workers[i].spin_takes.load(std::memory_order_relaxed);
        helper_sleep_takes += g_p2_pack_workers[i].sleep_takes.load(std::memory_order_relaxed);
    }
    fpga_log_line(true, "P2_HANDSHAKE", true,
        "helper_spin_us=%lld main_spin_us=%lld helper_spin_takes=%lld helper_sleep_takes=%lld "
        "main_spin_hits=%lld main_sleeps=%lld first_tile_4way_jobs=%lld",
        P2_HELPER_SPIN_US, P2_FINALIZE_SPIN_US, helper_spin_takes, helper_sleep_takes, g_p2_wait_spin_hits,
        g_p2_wait_sleeps, g_p2_first_tile_4way_jobs);
    fpga_log_line(true, "P2_CYCLE_PHASES", true,
        "enabled=%d cycles=%lld pre_us=%lld drain_us=%lld release_us=%lld act_us=%lld submit_us=%lld admit_us=%lld prefetch_us=%lld tail_us=%lld total_us=%lld",
        g_p2_cycle_phases_enabled ? 1 : 0, g_p2_cycle_count,
        g_p2_cycle_us[P2CP_PRE], g_p2_cycle_us[P2CP_DRAIN], g_p2_cycle_us[P2CP_RELEASE],
        g_p2_cycle_us[P2CP_ACT], g_p2_cycle_us[P2CP_SUBMIT], g_p2_cycle_us[P2CP_ADMIT],
        g_p2_cycle_us[P2CP_PREFETCH], g_p2_cycle_us[P2CP_TAIL],
        g_p2_cycle_us[P2CP_TOTAL]);
    fpga_log_line(true, "ZDMA_LEAN_SETUP", true,
        "lean_desc=%lld", g_zdma_lean_setup_desc);
    fpga_log_pack_breakdown("decode_total", -1, g_fpga_perf_decode.decode_tokens,
                            fpga_pack_detail_record(g_pack_detail_decode));
    fpga_log_pack_breakdown("process_total_including_startup", -1, -1,
                            fpga_pack_detail_record(g_pack_detail));
    if (g_p2_weight_residency_requested) {
        fpga_log_line(true, "P2 RESIDENCY SUMMARY", true,
            "scope=decode_total builds=%lld build_us_including_failed_attempts=%lld",
            g_p2_residency_decode_builds, g_p2_residency_decode_build_us);
        fpga_log_line(true, "P2 RESIDENCY SUMMARY", true,
            "Cấu hình\n"
        "  Bắt buộc bật = 1 | Được bật = %d\n"
        "  Số slot = %zu/%zu | Số bucket chỉ mục = %zu | Số lần dò tối đa = %zu\n"
        "Tra cứu\n"
        "  Số lần dò = %lld | Số lần hết lượt dò và chuyển sang staging trực tiếp = %lld | Số lần trúng = %lld | Số lần trượt = %lld\n"
        "  Số lần trúng metadata trên host = %lld | Số lần vô hiệu hóa metadata trên host = %lld\n"
        "Thời gian\n"
        "  Thời gian xây dựng(us) = %lld | Thời gian lựa chọn(us) = %lld | Thời gian kiểm tra metadata(us) = %lld\n"
        "  Thời gian xử lý tham số thường trú(us) = %lld | Thời gian đóng gói weight trực tiếp(us) = %lld\n"
        "  Số byte đóng gói weight trực tiếp = %llu | Tốc độ đóng gói weight trực tiếp suy ra(GB/s) = %.3f\n"
        "  Đóng gói trực tiếp có bao gồm scale hợp nhất = 1\n"
        "Dữ liệu tránh xử lý\n"
        "  Số byte tránh phải đóng gói trên CPU = %lld\n"
        "Nguyên nhân trượt\n"
        "  Số lần trượt do căn chỉnh = %lld | Số lần trượt do kích thước = %lld | Số lần trượt do xung đột = %lld\n"
        "  Số lần trượt do đánh dấu không hợp lệ = %lld | Số lần trượt do dữ liệu cũ = %lld | Số lần trượt do không khớp = %lld\n"
        "  Số lần trượt do dung lượng = %lld | Số lần trượt do chưa ở trạng thái yên = %lld | Số lần trượt do phạm vi = %lld\n"
        "  Số lần trượt do kiểm tra = %lld\n"
        "Dung lượng và xây dựng\n"
        "  Số lần xây dựng = %lld | Số lần xây dựng thất bại = %lld | Số byte logic = %lld | Số byte đã cấp phát = %llu\n"
        "  Số byte còn lại = %llu | Ngân sách bộ nhớ(byte) = %llu",
            g_p2_weight_residency_enabled ? 1 : 0, g_p2_resident_tile_count,
            g_p2_resident_tiles.size(), g_p2_residency_index.size(), P2_WEIGHT_RESIDENCY_INDEX_MAX_PROBES,
            g_p2_residency_probe_count, g_p2_residency_probe_exhausted, g_p2_residency_hits, g_p2_residency_misses,
            g_p2_residency_host_metadata_hits, g_p2_residency_host_metadata_invalidations,
            g_p2_residency_build_us, g_p2_residency_select_us,
            g_p2_residency_metadata_validate_us, g_p2_residency_resident_param_us,
            g_p2_residency_direct_weight_pack_us, (unsigned long long) g_p2_residency_direct_weight_pack_bytes,
            p2_direct_weight_pack_gb_s, g_p2_residency_avoided_cpu_pack_bytes,
            g_p2_residency_miss_alignment, g_p2_residency_miss_shape, g_p2_residency_miss_collision,
            g_p2_residency_miss_poison, g_p2_residency_miss_stale, g_p2_residency_miss_mismatch,
            g_p2_residency_miss_capacity, g_p2_residency_miss_quiescence, g_p2_residency_miss_range,
            g_p2_residency_miss_verify,
            g_p2_residency_builds, g_p2_residency_build_failures, g_p2_residency_logical_bytes,
            (unsigned long long) p2_residency_allocated_bytes, (unsigned long long) p2_residency_remaining_bytes,
            (unsigned long long) p2_residency_budget_bytes);
    }
    fpga_log_line(true, "CLEANUP", true,
        "Hoàn tất\n"
        "Thực thi\n"
        "  Số lần gọi FPGA = %lld | Số lần chạy VPU = %lld | Số lần từ chối = %lld | Số lần chuyển attention sang CPU = %lld\n"
        "  Số lần chuyển vocab projection sang CPU = %lld\n"
        "  Thời gian đã trôi qua(s) = %.3f | Khả năng hỗ trợ ping pong = %d | Khả năng hỗ trợ descriptor = %d | Bộ lập lịch = %d\n"
        "Cache\n"
        "  Số lần lượng tử hoá activation = %lld\n"
        "  Số lần staging weight trực tiếp = %lld\n"
        "  Thời gian đóng gói weight(ms) = %.3f\n"
        "Kiểm tra dữ liệu\n"
        "  Số lần tràn scale FP16 của activation = %lld\n"
        "Kiểm tra P2\n"
        "  Số lần mất dữ liệu stream P2 = %lld | Số lỗi stream P2 = %lld\n"
        "Lưu trú P2\n"
        "  Đã bật lưu trú P2 = %d | Số slot lưu trú P2 = %zu/%zu | Số lần xây dựng dữ liệu lưu trú P2 = %lld\n"
        "  Số lần trúng dữ liệu lưu trú P2 = %lld | Số lần trượt dữ liệu lưu trú P2 và staging trực tiếp = %lld\n"
        "  Số lần xây dựng dữ liệu lưu trú P2 thất bại = %lld | Số byte logic lưu trú P2 = %lld\n"
        "  Số byte đã cấp phát lưu trú P2 = %llu | Số byte còn lại lưu trú P2 = %llu | Số byte đóng gói weight trực tiếp P2 = %llu\n"
        "  Thời gian đóng gói weight trực tiếp P2(ms) = %.3f | Tốc độ đóng gói weight trực tiếp P2 suy ra(GB/s) = %.3f",
        g_fpga_count, g_fpga_vpu_runs, g_reject_count, g_attention_bypass_count, g_vocab_projection_bypass_count,
        elapsed_us > 0 ? (double) elapsed_us / 1000000.0 : 0.0,
        g_vpu_pingpong_supported ? 1 : 0, g_vpu_descriptor_supported ? 1 : 0, g_pingpong_scheduler_enabled ? 1 : 0,
        g_activation_cache_misses, g_weight_cache_misses, (double) g_weight_pack_us / 1000.0,
        g_activation_scale_fp16_overflows,
        g_pl_scale_stream_drops, g_pl_scale_stream_errors, g_p2_weight_residency_enabled ? 1 : 0,
        g_p2_resident_tile_count, g_p2_resident_tiles.size(), g_p2_residency_builds, g_p2_residency_hits,
        g_p2_residency_misses, g_p2_residency_build_failures, g_p2_residency_logical_bytes,
        (unsigned long long) p2_residency_allocated_bytes, (unsigned long long) p2_residency_remaining_bytes,
        (unsigned long long) g_p2_residency_direct_weight_pack_bytes,
        (double) g_p2_residency_direct_weight_pack_us / 1000.0, p2_direct_weight_pack_gb_s);
    fpga_bw_finish();
    fflush(fpga_log_fp());
    pthread_mutex_unlock(&g_mutex);
}

extern "C" int fpga_get_sequence_position(void) {
    return g_current_seq_pos;
}

extern "C" int fpga_perf_decode_get(fpga_perf_decode_data * data) {
    if (!data) {
        return 0;
    }

    *data = g_fpga_perf_decode;
    data->ip_compute_timing_valid = g_ip_timer_valid && data->ip_compute_us > 0 ? 1 : 0;
    if (!data->ip_compute_timing_valid) {
        data->ip_compute_us = -1;
    }
    data->run_fpga_gemvs = g_fpga_count;
    data->run_q8_unavailable_cpu_fallbacks = g_q8_unavailable_cpu_fallback_calls.load(std::memory_order_relaxed);
    data->run_rejects = g_reject_count;
    data->run_stream_drops = g_pl_scale_stream_drops;
    data->run_stream_errors = g_pl_scale_stream_errors;
    data->residency_slots_used = (int64_t) g_p2_resident_tile_count;
    data->residency_slots_total = (int64_t) g_p2_resident_tiles.size();
    data->residency_hits = g_p2_residency_hits;
    data->residency_misses = g_p2_residency_misses;
    return data->decode_tokens > 0 &&
           (data->h2ip_dma_us > 0 || data->ip2host_dma_us > 0) ? 1 : 0;
}

extern "C" void fpga_advance_sequence_position(int n_tokens) {
    if (n_tokens < 0 || g_current_seq_pos > INT_MAX - n_tokens) {
        fpga_fatal("invalid FPGA sequence advance current=%d delta=%d", g_current_seq_pos, n_tokens);
    }

    const int previous_graph_seq = g_current_seq_pos;
    if (g_token_timing.active && g_token_timing.graph_seq == previous_graph_seq) {
        fpga_token_timing_emit(previous_graph_seq + n_tokens, n_tokens, "sequence_advance", monotonic_now_us());
    }
    pthread_mutex_lock(&g_mutex);
    if (n_tokens == 1 && g_vocab_tail_start_us > 0) {
        const long long end_us = monotonic_now_us();
        if (end_us >= g_vocab_tail_start_us) {
            g_vocab_tail_us += end_us - g_vocab_tail_start_us;
            g_vocab_tail_tokens++;
        }
    }
    g_vocab_tail_start_us = 0;
    pthread_mutex_unlock(&g_mutex);
    g_current_seq_pos += n_tokens;
}

static bool should_bypass_vocab_projection_to_cpu(const char * tensor_name, int64_t k, int64_t n, int64_t m) {
    (void) tensor_name;
    return m == 1 && k > 0 && n >= g_vocab_projection_min_n;
}

// True for a MUL_MAT that fpga_try_matmul_extended() runs on the FPGA.
static bool fpga_node_runs_on_fpga(const struct ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const struct ggml_tensor * const src0 = node->src[0];
    const struct ggml_tensor * const src1 = node->src[1];
    return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
           strncmp(src0->name, "cache_k", 7) != 0 && strncmp(src0->name, "cache_v", 7) != 0 &&
           !should_bypass_vocab_projection_to_cpu(src0->name, src0->ne[0], src0->ne[1], src1->ne[1]);
}

// Thread 0, before a MUL_MAT node runs: remembers the weight of the next matmul of this graph that the FPGA
// will run, if that one has a single column.
extern "C" void fpga_hint_next_matmul(const struct ggml_cgraph * g, int node_n) {
    g_next_src0 = nullptr;
    if (!g_next_load_enabled) {
        return;
    }
    for (int i = node_n + 1; i < g->n_nodes; ++i) {
        const struct ggml_tensor * const node = g->nodes[i];
        if (!fpga_node_runs_on_fpga(node)) {
            continue;
        }
        if (node->src[1]->ne[1] == 1) {
            g_next_src0 = node->src[0];
        }
        return;
    }
}

extern "C" int fpga_try_matmul_extended(const struct ggml_tensor * src0,
                                        const struct ggml_tensor * src1,
                                        const struct ggml_tensor * dst,
                                        int                        ith,
                                        int                        layer_id,
                                        int                        seq_pos,
                                        int                        is_attention) {
    const char *  tensor_name        = tensor_name_or_unknown(src0);
    const int     effective_layer_id = infer_layer_id_from_name(tensor_name, layer_id);
    const int64_t probe_k            = src0 ? src0->ne[0] : 0;
    const int64_t probe_n            = src0 ? src0->ne[1] : 0;
    const int64_t probe_m            = src1 ? src1->ne[1] : 0;
    if (is_attention) {
        if (ith == 0) {
            spu_hold_forbid_cpu(src1);
            pthread_mutex_lock(&g_mutex);
            g_attention_bypass_count++;
            if (g_attention_bypass_count == 1) {
                LOGI("Attention do CPU xử lý; thời gian FPGA chỉ bao gồm các phép tính ma trận Q8_0");
            }
            pthread_mutex_unlock(&g_mutex);
        }
        return 0;
    }

    // Count only thread 0; other workers return without launching a job.
    const bool q8_f32_f32_candidate = src0 && src1 && dst && src0->type == GGML_TYPE_Q8_0 &&
                                      src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    if (ith == 0) {
        g_matmul_hook_calls.fetch_add(1, std::memory_order_relaxed);
        if (q8_f32_f32_candidate) {
            g_q8_candidate_calls.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (should_bypass_vocab_projection_to_cpu(tensor_name, probe_k, probe_n, probe_m)) {
        if (ith == 0) {
            spu_hold_forbid_cpu(src1);
            if (q8_f32_f32_candidate) {
                g_q8_intentional_cpu_bypass_calls.fetch_add(1, std::memory_order_relaxed);
            }
            pthread_mutex_lock(&g_mutex);
            g_vocab_projection_bypass_count++;
            g_vocab_tail_start_us = monotonic_now_us();
            if (g_vocab_projection_bypass_count == 1) {
                LOGI(
                    "Vocab projection do CPU xử lý | tensor = %s | Kích thước = K%lld_N%lld_M%lld | Ngưỡng N = %lld",
                    tensor_name, (long long) probe_k, (long long) probe_n, (long long) probe_m,
                    (long long) g_vocab_projection_min_n);
            }
            pthread_mutex_unlock(&g_mutex);
        }
        return 0;
    }

    const char * reason = nullptr;
    if (!fpga_validate_tensors(src0, src1, dst, true, &reason)) {
        if (ith == 0) {
            if (q8_f32_f32_candidate) {
                g_q8_unavailable_cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
            }
            const int64_t k = src0 ? src0->ne[0] : 0;
            const int64_t n = src0 ? src0->ne[1] : 0;
            const int64_t m = src1 ? src1->ne[1] : 0;
            pthread_mutex_lock(&g_mutex);
            g_reject_count++;
            LOGE("matmul rejected tensor=%s layer=%d shape=K%lld_N%lld_M%lld reason=%s action=abort_no_cpu_fallback",
                 tensor_name, effective_layer_id, (long long) k, (long long) n, (long long) m,
                 reason ? reason : "unknown");
            pthread_mutex_unlock(&g_mutex);
            fpga_fatal("CPU fallback matmul blocked tensor=%s layer=%d reason=%s", tensor_name, effective_layer_id,
                       reason ? reason : "unknown");
        }
        return 0;
    }

    if (!dma_is_mapped() || !vpu_is_mapped() || !ddr_is_mapped()) {
        if (ith == 0) {
            if (q8_f32_f32_candidate) {
                g_q8_unavailable_cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
            }
            LOGE("FPGA/ZDMA/VPU/DDR is not initialized for tensor=%s", tensor_name);
            fpga_fatal("FPGA/ZDMA/VPU/DDR is not initialized; refusing CPU fallback");
        }
        return 0;
    }

    if (ith != 0) {
        return FPGA_MATMUL_FPGA_DST;
    }

    pthread_mutex_lock(&g_mutex);

    const int64_t       k                       = src0->ne[0];
    const int64_t       n                       = src0->ne[1];
    const int64_t       m                       = src1->ne[1];
    fpga_token_timing_begin(seq_pos, m);
    fpga_stage_totals_t totals                  = {};

    const long long t0 = now_us();
    g_act_held = spu_hold_take(src1);
    const bool hw_ok = fpga_hw_q8_0_matmul_dma_to_ip(src0, src1, dst, &totals, tensor_name, effective_layer_id);
    g_act_held = false;
    const long long t1 = now_us();
    if (!hw_ok) {
        pthread_mutex_unlock(&g_mutex);
        fpga_fatal("ZDMA-to-IP/VPU matmul failed tensor=%s layer=%d shape=K%lld_N%lld_M%lld; refusing CPU fallback",
                   tensor_name, effective_layer_id, (long long) k, (long long) n, (long long) m);
    }

    g_fpga_count++;
    g_fpga_vpu_runs += totals.vpu_runs;
    g_weight_cache_misses += totals.weight_cache_misses;
    fpga_token_timing_accumulate(totals, t1 - t0, tensor_name);
    pthread_mutex_unlock(&g_mutex);
    return FPGA_MATMUL_FPGA_DST;
}

extern "C" void fpga_reset_kv_cache(void) {
    pthread_mutex_lock(&g_mutex);
    if (g_token_timing.active) {
        fpga_token_timing_emit(g_token_timing.graph_seq, 0, "kv_cache_reset_incomplete", monotonic_now_us());
    }
    g_current_seq_pos = 0;
    pthread_mutex_unlock(&g_mutex);
}

// ===== 13. Summary log tables =====

static fpga_pack_breakdown_log_t fpga_pack_detail_record(
        const std::array<long long, PACK_DETAIL_COUNT> & d) {
    return {d[PACK_TOTAL], d[PACK_SERIAL], d[PACK_DISPATCH], d[PACK_MAIN], d[PACK_FENCE], d[PACK_WAIT],
            d[PACK_HELPER], d[PACK_SERIAL_JOBS], d[PACK_PARALLEL_JOBS], d[PACK_RESERVE_LOCK],
            d[PACK_RESERVE_BODY], d[PACK_RESERVE_UNLOCK], d[PACK_SUBMIT_LOCK], d[PACK_SUBMIT_BODY],
            d[PACK_SUBMIT_SIGNAL], d[PACK_SUBMIT_UNLOCK]};
}

static fpga_bottleneck_category_t fpga_bottleneck_category(const char * tensor_name) {
    if (!tensor_name) {
        return FPGA_BOTTLENECK_OTHER;
    }
    if (strstr(tensor_name, ".ffn_gate.") != nullptr) {
        return FPGA_BOTTLENECK_FFN_GATE;
    }
    if (strstr(tensor_name, ".ffn_up.") != nullptr) {
        return FPGA_BOTTLENECK_FFN_UP;
    }
    if (strstr(tensor_name, ".ffn_down.") != nullptr) {
        return FPGA_BOTTLENECK_FFN_DOWN;
    }
    if (strstr(tensor_name, ".attn_") != nullptr || strstr(tensor_name, ".attention.") != nullptr) {
        return FPGA_BOTTLENECK_ATTN;
    }
    return FPGA_BOTTLENECK_OTHER;
}

static void fpga_token_timing_reset(void) {
    g_token_timing = {};
    g_zdma_split = {};
    g_early_graph = {};
    g_p3_graph_mode_switches_start = g_p3_mode_switches;
    g_p2_residency_graph_builds_start = 0;
    g_p2_residency_graph_build_us_start = 0;
}

static bool fpga_token_timing_emit(int next_graph_seq,
                                   int64_t     ubatch_tokens,
                                   const char * reason,
                                   long long    end_mono_us,
                                   bool         force_flush) {
    if (!g_token_timing.active) {
        return false;
    }
    if (end_mono_us <= 0) {
        end_mono_us = monotonic_now_us();
    }
    const long long token_wall_us =
        end_mono_us >= g_token_timing.start_mono_us ? end_mono_us - g_token_timing.start_mono_us : 0;
    const long long h2ip_dma_us = g_token_timing.act_dma_us + g_token_timing.weight_dma_us +
                                  g_token_timing.scale_dma_us + g_token_timing.scratch_dma_us;
    const long long token_read_us = g_token_timing.ip2host_dma_us + g_token_timing.host_read_us;
    const long long device_span_us =
        g_token_timing.first_ip_launch_mono_us > 0 &&
                g_token_timing.last_ip_output_ready_mono_us >= g_token_timing.first_ip_launch_mono_us ?
            g_token_timing.last_ip_output_ready_mono_us - g_token_timing.first_ip_launch_mono_us :
            0;
    const bool decode_token = ubatch_tokens == 1 && g_token_timing.first_m == 1;
    if (fpga_bw_enabled()) {
        static_assert(std::tuple_size<decltype(g_zdma_split)>::value == FPGA_BW_DMA_TYPES, "ZDMA type count changed");
        fpga_bw_dma_t dma[FPGA_BW_DMA_TYPES];
        for (size_t i = 0; i < FPGA_BW_DMA_TYPES; ++i) {
            dma[i].desc    = g_zdma_split[i].desc;
            dma[i].bytes   = g_zdma_split[i].bytes;
            dma[i].busy_us = g_zdma_split[i].wait_us;
        }
        fpga_bw_token_end(decode_token, token_wall_us, dma);
    }
    const char * scope = decode_token ? "decode_token" : (ubatch_tokens > 0 ? "prefill_or_ubatch" : "incomplete");
    fpga_dma_profile_graph_end(scope, decode_token, true);
    fpga_log_graph_header(g_token_timing.graph_seq, scope);
    std::array<long long, PACK_DETAIL_COUNT> pack_delta = {};
    for (size_t i = 0; i < pack_delta.size(); ++i) {
        pack_delta[i] = g_pack_detail[i] - g_pack_detail_snapshot[i];
        if (decode_token) {
            g_pack_detail_decode[i] += pack_delta[i];
        }
    }
    g_pack_detail_snapshot = g_pack_detail;
    if (decode_token) {
        ++g_summary_detail_decode_tokens;
        ++g_fpga_perf_decode.decode_tokens;
        g_fpga_perf_decode.decode_wall_us += token_wall_us;
        g_fpga_perf_decode.fpga_matmuls += g_token_timing.matmuls;
        g_fpga_perf_decode.vpu_runs += g_token_timing.vpu_runs;
        g_fpga_perf_decode.ip_compute_us += g_token_timing.ip_compute_us;
        g_fpga_perf_decode.h2ip_dma_us += h2ip_dma_us;
        g_fpga_perf_decode.ip2host_dma_us += g_token_timing.ip2host_dma_us;
        g_fpga_perf_decode.host_result_us += g_token_timing.host_read_us;
        g_fpga_perf_decode.preparation_us += g_token_timing.prep_us;
        g_fpga_perf_decode.direct_weight_pack_us += g_token_timing.prep_direct_weight_pack_us;
        g_fpga_perf_decode.scale_pack_us += g_token_timing.prep_scale_pack_us;
        g_fpga_perf_decode.zdma_descriptors += g_token_timing.zdma_descriptors;
        g_fpga_perf_decode.zdma_bytes += g_token_timing.zdma_bytes;
        g_fpga_perf_decode.zdma_elapsed_us += g_token_timing.zdma_elapsed_us;
        g_fpga_perf_decode.pingpong_handoffs += g_token_timing.scheduler_handoffs;
        g_fpga_perf_decode.pingpong_bank_jobs[0] += g_token_timing.bank_jobs[0];
        g_fpga_perf_decode.pingpong_bank_jobs[1] += g_token_timing.bank_jobs[1];
        g_fpga_perf_decode.pingpong_prepare_overlap_us += g_token_timing.scheduler_prepare_overlap_us;
        g_fpga_perf_decode.pingpong_prepare_late_us += g_token_timing.scheduler_prepare_late_us;
        g_fpga_perf_decode.pingpong_prepare_late_jobs += g_token_timing.scheduler_prepare_late_jobs;
    }
    const bool sampled_detail = g_summary_detail_after_error ||
                                (decode_token &&
                                 (g_summary_detail_decode_tokens == 1 ||
                                  (g_summary_detail_every > 0 &&
                                   (g_summary_detail_decode_tokens % g_summary_detail_every) == 0)));
    const long long graph_builds = g_p2_residency_builds - g_p2_residency_graph_builds_start;
    // build_us includes time spent in failed build attempts, as in the lifetime counter.
    const long long graph_build_us = g_p2_residency_build_us - g_p2_residency_graph_build_us_start;
    if (decode_token) {
        g_p2_residency_decode_builds += graph_builds;
        g_p2_residency_decode_build_us += graph_build_us;
    }
    fpga_log_line(true, "P2 RESIDENCY SUMMARY", force_flush,
                  "scope=graph Graph=%d decode=%d builds=%lld build_us_including_failed_attempts=%lld "
                  "decode_builds=%lld decode_build_us_including_failed_attempts=%lld",
                  g_token_timing.graph_seq, decode_token ? 1 : 0, graph_builds, graph_build_us,
                  g_p2_residency_decode_builds, g_p2_residency_decode_build_us);
    g_token_timing.p3_mode_switches = g_p3_mode_switches - g_p3_graph_mode_switches_start;
    g_summary_detail_after_error = false;

    fpga_token_timing_log_t report = {};
    report.graph_seq = g_token_timing.graph_seq;
    report.force_flush = force_flush;
    report.p3_jobs = g_token_timing.p3_jobs;
    report.drain_wait_us = g_token_timing.drain_wait_us;
    report.drain_wait_jobs = g_token_timing.drain_wait_jobs;
    report.scratch_dma_us = g_token_timing.scratch_dma_us;
    report.scratch_bytes = g_token_timing.scratch_bytes;
    report.scratch_mmio_jobs = g_token_timing.scratch_mmio_jobs;
    report.scratch_desc = g_token_timing.scratch_desc;
    report.p3_reject_delta = g_token_timing.p3_reject_delta;
    report.p3_mode_switches = g_token_timing.p3_mode_switches;

    {
        report.timing_enabled = true;
        report.bottleneck_summary_enabled = true;
        report.compute_watch_enabled = g_ip_timer_valid;
        report.sampled_detail = sampled_detail;
        report.force_flush = force_flush;
        report.next_graph_seq = next_graph_seq;
        report.ubatch_tokens = (long long) ubatch_tokens;
        report.scope = scope;
        report.reason = reason;
        report.token_wall_us = token_wall_us;
        report.h2ip_dma_us = h2ip_dma_us;
        report.token_read_us = token_read_us;
        report.device_span_us = device_span_us;
        report.max_descriptor_bytes = g_zdma_max_transfer_bytes;
        report.graph_seq = g_token_timing.graph_seq;
        report.matmuls = g_token_timing.matmuls;
        report.vpu_runs = g_token_timing.vpu_runs;
        report.prep_us = g_token_timing.prep_us;
        report.prep_weight_select_us = g_token_timing.prep_weight_select_us;
        report.prep_direct_weight_pack_us = g_token_timing.prep_direct_weight_pack_us;
        report.prep_scale_pack_us = g_token_timing.prep_scale_pack_us;
        report.prep_act_pack_us = g_token_timing.prep_act_pack_us;
        report.matmul_wall_us = g_token_timing.matmul_wall_us;
        report.act_dma_us = g_token_timing.act_dma_us;
        report.weight_dma_us = g_token_timing.weight_dma_us;
        report.scale_dma_us = g_token_timing.scale_dma_us;

        report.ip_compute_us = g_token_timing.ip_compute_us;
        report.ip2host_dma_us = g_token_timing.ip2host_dma_us;
        report.host_read_us = g_token_timing.host_read_us;
        report.host_accum_us = g_token_timing.host_accum_us;
        report.scheduler_prepare_overlap_us = g_token_timing.scheduler_prepare_overlap_us;
        report.scheduler_prepare_late_us = g_token_timing.scheduler_prepare_late_us;
        report.scheduler_prepare_headroom_us = g_token_timing.scheduler_prepare_headroom_us;
        report.scheduler_output_to_launch_us = g_token_timing.scheduler_output_to_launch_us;
        report.scheduler_retire_to_launch_us = g_token_timing.scheduler_retire_to_launch_us;
        report.scheduler_handoffs = g_token_timing.scheduler_handoffs;
        report.scheduler_prepare_late_jobs = g_token_timing.scheduler_prepare_late_jobs;
        report.zdma_descriptors = g_token_timing.zdma_descriptors;
        report.zdma_polls = g_token_timing.zdma_polls;
        report.zdma_zero_poll_descriptors = g_token_timing.zdma_zero_poll_descriptors;
        report.zdma_saw_enabled_descriptors = g_token_timing.zdma_saw_enabled_descriptors;
        report.zdma_elapsed_us = g_token_timing.zdma_elapsed_us;
        report.zdma_bytes = g_token_timing.zdma_bytes;
        report.zdma_act_descriptors = g_token_timing.zdma_act_descriptors;
        report.zdma_weight_descriptors = g_token_timing.zdma_weight_descriptors;
        report.zdma_scale_descriptors = g_token_timing.zdma_scale_descriptors;
        report.zdma_result_descriptors = g_token_timing.zdma_result_descriptors;
        report.zdma_other_descriptors = g_token_timing.zdma_other_descriptors;
        report.activation_bytes = g_token_timing.activation_bytes;
        report.weight_bytes = g_token_timing.weight_bytes;
        report.scale_bytes = g_token_timing.scale_bytes;
        report.result_bytes = g_token_timing.result_bytes;
        const int category_order[5] = { FPGA_BOTTLENECK_ATTN, FPGA_BOTTLENECK_FFN_GATE,
                                        FPGA_BOTTLENECK_FFN_UP, FPGA_BOTTLENECK_FFN_DOWN,
                                        FPGA_BOTTLENECK_OTHER };
        static_assert(FPGA_BOTTLENECK_CATEGORY_COUNT == 5, "token log category count changed");
        for (int category = 0; category < 5; ++category) {
            report.category_matmuls[category] = g_token_timing.category_matmuls[category_order[category]];
            report.category_runs[category] = g_token_timing.category_runs[category_order[category]];
            report.category_wall_us[category] = g_token_timing.category_wall_us[category_order[category]];
            report.category_prep_us[category] = g_token_timing.category_prep_us[category_order[category]];
            report.category_compute_us[category] = g_token_timing.category_compute_us[category_order[category]];
            report.category_dma_us[category] = g_token_timing.category_dma_us[category_order[category]];
        }
        for (int bank = 0; bank < 2; ++bank) {
            report.bank_h2ip_us[bank] = g_token_timing.bank_h2ip_us[bank];
            report.bank_compute_us[bank] = g_token_timing.bank_compute_us[bank];
            report.bank_ip2host_us[bank] = g_token_timing.bank_ip2host_us[bank];
            report.bank_host_read_us[bank] = g_token_timing.bank_host_read_us[bank];
            report.bank_jobs[bank] = g_token_timing.bank_jobs[bank];
        }
        fpga_log_token_timing(report);
        {
            static const char * const types[] = { "ACT", "WEIGHT", "SPU_SCALE", "RESULT", "OTHER" };
            for (size_t type = 0; type < g_zdma_split.size(); ++type) {
                const fpga_zdma_split_t & split = g_zdma_split[type];
                fpga_log_line(true, "ZDMA_SPLIT", force_flush,
                              "Graph=%d type=%s desc=%lld bytes=%lld setup_us=%lld wait_us=%lld hook_us=%lld "
                              "hook_calls=%lld done_after_hook=%lld polls=%lld",
                              g_token_timing.graph_seq, types[type], split.desc, split.bytes, split.setup_us,
                              split.wait_us, split.hook_us, split.hook_calls, split.done_after_hook, split.polls);
            }
            char scope_graph[32];
            snprintf(scope_graph, sizeof(scope_graph), "Graph=%d ", g_token_timing.graph_seq);
            fpga_early_log("EARLY_LOAD", scope_graph, g_early_graph, g_early_load_enabled, force_flush);
        }
    }
    fpga_dma_profile_graph_emit();
    if (!decode_token) {
        fpga_log_pack_breakdown(scope, g_token_timing.graph_seq, ubatch_tokens,
                                fpga_pack_detail_record(pack_delta));
    }
    if (decode_token) {
        fpga_log_result_overlap(g_token_timing.graph_seq, true,
                                g_token_timing.result_overlap_jobs, g_token_timing.result_overlap_host_us);
        fpga_log_p3_split(report, true, true);
    }
    fpga_log_token_diagnostics(report);
    fpga_token_timing_reset();
    return true;
}

static bool fpga_token_timing_emit_final(long long end_mono_us) {
    if (!g_token_timing.active) {
        return false;
    }
    return fpga_token_timing_emit(g_token_timing.graph_seq, g_token_timing.first_m, "cleanup_final", end_mono_us,
                                  true);
}

static void fpga_token_timing_begin(int graph_seq, int64_t m) {
    const long long now = monotonic_now_us();
    if (g_token_timing.active && g_token_timing.graph_seq != graph_seq) {
        const int inferred_delta = graph_seq > g_token_timing.graph_seq ? graph_seq - g_token_timing.graph_seq : 0;
        fpga_token_timing_emit(graph_seq, inferred_delta, "observed_sequence_change_without_advance_hook", now);
    }
    if (!g_token_timing.active) {
        fpga_dma_profile_graph_begin(graph_seq);
        g_p3_graph_mode_switches_start = g_p3_mode_switches;
        g_p2_residency_graph_builds_start = g_p2_residency_builds;
        g_p2_residency_graph_build_us_start = g_p2_residency_build_us;
        g_token_timing.active              = true;
        g_token_timing.graph_seq           = graph_seq;
        g_token_timing.first_m             = m;
        g_token_timing.start_mono_us       = now;
        g_token_timing.last_update_mono_us = now;
        fpga_bw_token_begin(m == 1);
    }
}

static void fpga_token_timing_accumulate(const fpga_stage_totals_t & totals, long long matmul_wall_us,
                                                 const char * tensor_name) {
    if (!g_token_timing.active) {
        return;
    }
    g_token_timing.matmuls++;
    g_token_timing.vpu_runs += totals.vpu_runs;
    g_token_timing.prep_us += totals.prep_us;
    g_token_timing.prep_weight_select_us += totals.prep_weight_select_us;
    g_token_timing.prep_direct_weight_pack_us += totals.prep_direct_weight_pack_us;
    g_token_timing.prep_scale_pack_us += totals.prep_scale_pack_us;
    g_token_timing.prep_act_pack_us += totals.prep_act_pack_us;
    g_token_timing.matmul_wall_us += matmul_wall_us;
    g_token_timing.act_dma_us += totals.dma_act_us;
    g_token_timing.weight_dma_us += totals.dma_weight_us;
    g_token_timing.scale_dma_us += totals.dma_scale_us;
    g_token_timing.p3_jobs += totals.p3_jobs;
    g_token_timing.drain_wait_us += totals.drain_wait_us;
    g_token_timing.drain_wait_jobs += totals.drain_wait_jobs;
    g_token_timing.scratch_dma_us += totals.scratch_dma_us;
    g_token_timing.scratch_bytes += totals.scratch_bytes;
    g_token_timing.scratch_mmio_jobs += totals.scratch_mmio_jobs;
    g_token_timing.scratch_desc += totals.scratch_desc;
    g_token_timing.p3_reject_delta += totals.p3_reject_delta;
    g_token_timing.p3_mode_switches += totals.p3_mode_switches;

    g_token_timing.ip_compute_us += totals.ip_compute_us;
    g_token_timing.ip2host_dma_us += totals.dma_result_us;
    g_token_timing.host_read_us += totals.host_result_us;
    g_token_timing.host_accum_us += totals.host_accum_us;
    g_token_timing.scheduler_prepare_overlap_us += totals.scheduler_prepare_overlap_us;
    g_token_timing.scheduler_prepare_late_us += totals.scheduler_prepare_late_us;
    g_token_timing.scheduler_prepare_headroom_us += totals.scheduler_prepare_headroom_us;
    g_token_timing.scheduler_output_to_launch_us += totals.scheduler_output_to_launch_us;
    g_token_timing.scheduler_retire_to_launch_us += totals.scheduler_retire_to_launch_us;
    g_token_timing.scheduler_handoffs += totals.scheduler_handoffs;
    g_token_timing.scheduler_prepare_late_jobs += totals.scheduler_prepare_late_jobs;
    g_token_timing.result_overlap_jobs += totals.result_overlap_jobs;
    g_token_timing.result_overlap_host_us += totals.result_overlap_host_us;
    const int category = (int) fpga_bottleneck_category(tensor_name);
    g_token_timing.category_matmuls[category]++;
    g_token_timing.category_runs[category] += totals.vpu_runs;
    g_token_timing.category_wall_us[category] += matmul_wall_us;
    g_token_timing.category_prep_us[category] += totals.prep_us;
    g_token_timing.category_compute_us[category] += totals.ip_compute_us;
    g_token_timing.category_dma_us[category] += totals.dma_act_us + totals.dma_weight_us + totals.dma_scale_us + totals.scratch_dma_us +
                                                 totals.dma_result_us;
    for (int bank = 0; bank < 2; ++bank) {
        g_token_timing.bank_h2ip_us[bank] += totals.bank_h2ip_us[bank];
        g_token_timing.bank_compute_us[bank] += totals.bank_compute_us[bank];
        g_token_timing.bank_ip2host_us[bank] += totals.bank_ip2host_us[bank];
        g_token_timing.bank_host_read_us[bank] += totals.bank_host_read_us[bank];
        g_token_timing.bank_jobs[bank] += totals.bank_jobs[bank];
    }
    if (totals.first_ip_launch_mono_us > 0 &&
        (g_token_timing.first_ip_launch_mono_us == 0 ||
         totals.first_ip_launch_mono_us < g_token_timing.first_ip_launch_mono_us)) {
        g_token_timing.first_ip_launch_mono_us = totals.first_ip_launch_mono_us;
    }
    if (totals.last_ip_output_ready_mono_us > g_token_timing.last_ip_output_ready_mono_us) {
        g_token_timing.last_ip_output_ready_mono_us = totals.last_ip_output_ready_mono_us;
    }
    g_token_timing.activation_bytes += totals.activation_bytes;
    g_token_timing.weight_bytes += totals.weight_bytes;
    g_token_timing.scale_bytes += totals.scale_bytes;
    g_token_timing.result_bytes += totals.result_bytes;
    g_token_timing.last_update_mono_us = monotonic_now_us();
}
