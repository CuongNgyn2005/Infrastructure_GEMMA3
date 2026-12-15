#pragma once

#include <cstddef>
#include <cstdint>

#include "quants.h"

struct ggml_tensor;

// Emit the canonical VPU2 pair-major Q8_0 weight layout for one contiguous
// range of even/odd row pairs. The caller owns mapping, synchronization, and
// worker scheduling; this module owns only the Q8 byte transformation.
bool fpga_pack_direct_weight_pair_range(
    volatile uint32_t *       dst_words,
    const struct ggml_tensor * src0,
    const void *               weight_data_base,
    int64_t                    row0,
    int64_t                    k_block0,
    int                        rows,
    int                        group_blocks,
    int                        group_beats,
    size_t                     pair_begin,
    size_t                     pair_end,
    bool                       wide_stores,
    size_t *                   written_words);

// Packs pair-major Q8_0 weights and their row-major P2 scale entries in one pass.
// activation_data_base is a contiguous block_q8_0 group; its d field is read as raw FP16 bits.
bool fpga_pack_direct_weight_scale_pair_range(
    volatile uint32_t *       weight_dst_words,
    volatile uint32_t *       scale_dst_words,
    const struct ggml_tensor * src0,
    const void *               weight_data_base,
    const void *               activation_data_base,
    int64_t                    row0,
    int64_t                    k_block0,
    int                        rows,
    int                        group_blocks,
    int                        group_beats,
    size_t                     pair_begin,
    size_t                     pair_end,
    bool                       wide_stores,
    size_t *                   written_weight_words,
    size_t *                   written_scale_entries);

// Raw FP16 P3 PARAM stores: no destination reads and no stores wider than 64 bits.
void fpga_p3_store_scale_row(volatile uint16_t * dst, const uint16_t * src, int count);

bool fpga_pack_direct_weight_p3scale_pair_range(
    volatile uint32_t *       weight_dst_words,
    volatile uint16_t *       scale_dst_halves,
    const struct ggml_tensor * src0,
    const void *               weight_data_base,
    int64_t                    row0,
    int64_t                    k_block0,
    int                        rows,
    int                        group_blocks,
    int                        group_beats,
    size_t                     pair_begin,
    size_t                     pair_end,
    bool                       wide_stores,
    size_t *                   written_weight_words,
    size_t *                   written_scale_entries);

// Pack raw activation FP16 halves into little-endian SCRATCH words, zeroing padding.
bool fpga_p3_pack_scratch_words(const block_q8_0 * act, int group_blocks,
                                uint32_t * out_words, size_t word_count);

// Configure before creating any pack helper; immutable while helpers exist.
void fpga_q8_pack_set_pair_stores(bool enable);
bool fpga_q8_pack_pair_stores_enabled(void);

// Dual weight port: even row pairs first, then odd pairs, in one slot. Set before any pack runs.
void fpga_q8_pack_set_split_pairs(bool enable);
bool fpga_q8_pack_split_pairs_enabled(void);
