#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

// Decode-only host-observed FPGA timings. DMA stages exclude CPU result
// reading/conversion/accumulation, which is recorded separately. Compute is START to the
// last result row, sampled per tile geometry and applied to every job of that geometry;
// it is not an FPGA hardware cycle counter.
struct fpga_perf_decode_data {
    int64_t decode_tokens;
    int64_t decode_wall_us;
    int64_t fpga_matmuls;
    int64_t vpu_runs;
    int64_t ip_compute_us; // -1 when ip_compute_timing_valid is 0.
    int ip_compute_timing_valid;
    int64_t h2ip_dma_us;   // excludes WEIGHT prefetch, which overlaps IP compute.
    int64_t ip2host_dma_us;
    int64_t host_result_us;
    int64_t preparation_us;
    int64_t direct_weight_pack_us;
    int64_t scale_pack_us;
    int64_t zdma_descriptors;
    uint64_t zdma_bytes;
    int64_t zdma_elapsed_us;
    int64_t pingpong_handoffs;
    int64_t pingpong_bank_jobs[2];
    int64_t pingpong_prepare_overlap_us;
    int64_t pingpong_prepare_late_us;
    int64_t pingpong_prepare_late_jobs;
    int64_t run_fpga_gemvs;
    int64_t run_q8_unavailable_cpu_fallbacks;
    int64_t run_rejects;
    int64_t run_stream_drops;
    int64_t run_stream_errors;
    int64_t residency_slots_used;
    int64_t residency_slots_total;
    int64_t residency_hits;
    int64_t residency_misses;
};

// Return values from fpga_try_matmul_extended().
enum fpga_matmul_route {
    FPGA_MATMUL_NOT_HANDLED = 0,
    FPGA_MATMUL_FPGA_DST    = 1,
};

int  fpga_init(void);
void fpga_cleanup(void);

int  fpga_get_sequence_position(void);
void fpga_advance_sequence_position(int n_tokens);
int  fpga_perf_decode_get(struct fpga_perf_decode_data * data);

// High-level hook called from ggml-cpu.c.
// src0 = Q8_0 weights, src1 = F32 activations, dst = F32 output.
int fpga_try_matmul_extended(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int ith,
    int layer_id,
    int seq_pos,
    int is_attention);

void fpga_reset_kv_cache(void);

// TASK P0 (FPGA_OP_PROFILE=1): wall time per op over decode graphs, kept by thread 0 in ggml-cpu.c.
#define FPGA_OP_PROFILE_MAX_BUCKETS 128
struct fpga_op_profile_bucket {
    const char * name;      // ggml_op_name, or ggml_unary_op_name / ggml_glu_op_name for UNARY / GLU
    int64_t      calls;
    int64_t      total_ns;  // compute plus the barrier after it, seen by thread 0
};
// Copies at most max_buckets buckets and returns how many; returns -1 when FPGA_OP_PROFILE is off.
int fpga_op_profile_get(struct fpga_op_profile_bucket * out, int max_buckets, int64_t * decode_graphs,
                        int64_t * graph_total_ns);

// TASK P1: RMSNorm(+MUL), RoPE NEOX, Softmax and GEGLU on SPU (fp32).
struct ggml_cgraph;
// ops.cpp: the forward RoPE cos/sin cache of a ROPE node at position pos (ne0 floats, {cos, sin} pairs).
void ggml_cpu_rope_cache_for_node(const struct ggml_tensor * dst, int64_t pos, float * cache);
// FPGA_SPU_OPS (default 1, "0" = off) and FPGA_SPU_VERIFY=1; read once from the environment.
int fpga_spu_ops_env_enabled(void);
int fpga_spu_verify_env_enabled(void);
// 0 = CPU, 1 = SPU single node, 2 = SPU fused RMS_NORM + next MUL. Pure function of the graph and the env.
int fpga_spu_node_class(const struct ggml_cgraph * g, int node_n);
// Thread 0, before the first node of a graph: forgets a Q8 result that an aborted graph left in the PL.
void fpga_spu_graph_begin(void);
// Thread 0 only. Writes the node's result (the MUL's for class 2) into dst; fatal on any unsupported case.
// A result that only FPGA matmuls read may stay in the PL as Q8 instead; dst is then not written.
void fpga_spu_run_node(const struct ggml_cgraph * g, int node_n);
// Verify mode: thread 0 runs the SPU into a host scratch copy before the CPU computes the node(s),
// then compares it bit by bit with dst after the CPU compute.
void fpga_spu_verify_begin(const struct ggml_cgraph * g, int node_n);
void fpga_spu_verify_end(const struct ggml_cgraph * g, int node_n);

// Thread 0, before a GGML_OP_MUL_MAT node runs: lets the FPGA load the first tile of the graph's next FPGA
// matmul while the last tile of this one computes.
void fpga_hint_next_matmul(const struct ggml_cgraph * g, int node_n);

#ifdef __cplusplus
}
#endif
