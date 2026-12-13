#pragma once

#include <cstddef>

// Opt-in bandwidth report (FPGA_BW_REPORT=1). Every function is called on the serialized host
// path; when the flag is off they return at once and touch no clock, register or log.
struct fpga_bw_dma_t {
    long long desc = 0, bytes = 0, busy_us = 0;
};
// ACT, WEIGHT, SCALE, RESULT, prefetched WEIGHT: the order of g_zdma_split in fpga_host.cpp.
static constexpr size_t FPGA_BW_DMA_TYPES = 5;

bool fpga_bw_enabled();
// apm_dev is the UIO node of the DDR-controller monitor, or nullptr when it was not found.
void fpga_bw_start(const char * apm_dev, size_t apm_bytes);
void fpga_bw_set_dma_probe(double ddr_to_ddr_gbps);
void fpga_bw_token_begin(bool decode);
void fpga_bw_token_end(bool decode, long long wall_us, const fpga_bw_dma_t (&dma)[FPGA_BW_DMA_TYPES]);
// Restores the monitor and writes the report.
void fpga_bw_finish();
