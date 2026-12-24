#pragma once

#include <cstddef>

// Opt-in bandwidth report (FPGA_BW_REPORT=1). Every function is called on the serialized host
// path; when the flag is off they return at once and touch no clock, register or log.
struct fpga_bw_dma_t {
    long long desc = 0, bytes = 0, busy_us = 0;
};
// ACT, WEIGHT, SCALE, RESULT, prefetched WEIGHT: the order of g_zdma_split in fpga_host.cpp.
static constexpr size_t FPGA_BW_DMA_TYPES = 5;

// Start-up probe of two ZDMA channels. Index 0 and 1: one channel alone; index 2: both at once, summed.
struct fpga_bw_dual_t {
    const char * note = nullptr;  // static string with the reason when the probe is not valid
    double read_gbps[3] = {}, copy_gbps[3] = {};
    double ddr_read_bytes = 0.0, expected_bytes = 0.0;  // DDR port 5 count while both channels read
};

bool fpga_bw_enabled();
// apm_dev is the UIO node of the DDR-controller monitor, or nullptr when it was not found.
// weight_ports is the number of IP slave ports that carry WEIGHT (1 or 2).
void fpga_bw_start(const char * apm_dev, size_t apm_bytes, int weight_ports);
void fpga_bw_set_dma_probe(double ddr_to_ddr_gbps);
void fpga_bw_set_dual_probe(const fpga_bw_dual_t & result);
// Counts DDR port 5 reads around one start-up probe run. begin returns false without the monitor.
bool   fpga_bw_probe_begin();
double fpga_bw_probe_end();
void fpga_bw_token_begin(bool decode);
void fpga_bw_token_end(bool decode, long long wall_us, const fpga_bw_dma_t (&dma)[FPGA_BW_DMA_TYPES]);
// Restores the monitor and writes the report.
void fpga_bw_finish();
