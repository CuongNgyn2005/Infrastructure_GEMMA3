#!/usr/bin/env python3
"""PS AXI port widths: the real functions of fpga_host.cpp run against fake PS registers."""
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "ggml/src/ggml-cpu/fpga_host.cpp").read_text(encoding="utf-8")


def definition(signature):
    start = SOURCE.index(signature)
    while SOURCE.find(";", start) < SOURCE.index("{", start):  # skip forward declarations
        start = SOURCE.index(signature, start + 1)
    return SOURCE[start:SOURCE.index("\n}\n", start) + 3]


# HPM before the first PL access.
init = SOURCE[SOURCE.index('fpga_p2_init_breadcrumb("phase=mapping begin")'):]
order = [init.index(x) for x in (
    "p2_zdma_preinit_passive_gate()", "fpga_ps_set_hpm_width();", "fpga_dma_init()", "vpu_rd32(")]
assert order == sorted(order), order

FUNCS = "\n".join(definition(s) for s in (
    "static bool fpga_read_phys32(", "static void fpga_ps_set_port_width(",
    "static void fpga_ps_set_hpm_width("))

CPP = r'''
#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
static constexpr uint64_t FPD_SLCR_AFI_FS_PHYS = 0xFD615000ULL;
static uint32_t page[1024];
static bool fail_read, fail_rw, fail_map;
static int fds, maps, rw_opens;
static std::string logs;
static std::string fmt_text(const char * f, va_list ap) { char b[512]; vsnprintf(b, sizeof(b), f, ap); return b; }
static void fpga_log_line(bool, const char * tag, bool flush, const char * f, ...) {
    assert(flush); va_list ap; va_start(ap, f); logs += std::string("[") + tag + "] " + fmt_text(f, ap) + "\n"; va_end(ap);
}
[[noreturn]] static void fpga_fatal(const char * f, ...) {
    va_list ap; va_start(ap, f); std::string t = fmt_text(f, ap); va_end(ap); throw std::runtime_error(t);
}
static void mmio_fence() {}
static int fake_open(const char * p, int fl) {
    assert(!strcmp(p, "/dev/mem") && (fl & O_SYNC) && (fl & O_CLOEXEC));
    const bool rw = (fl & O_ACCMODE) == O_RDWR;
    if (rw ? fail_rw : fail_read) return -1;
    rw_opens += rw; ++fds; return rw ? 8 : 7;
}
static int fake_close(int) { --fds; return 0; }
static void * fake_mmap(void *, size_t n, int prot, int, int fd, off_t off) {
    assert(n == 4096 && off == 0xFD615000);
    const bool rw = (prot & PROT_WRITE) != 0; assert(rw == (fd == 8));
    if (rw && fail_map) return MAP_FAILED;
    ++maps; return page;
}
static int fake_munmap(void *, size_t) { --maps; return 0; }
#define open fake_open
#define close fake_close
#define mmap fake_mmap
#define munmap fake_munmap
@FUNCS@
static void reset(uint32_t afi) {
    memset(page, 0xAB, sizeof(page)); page[0] = afi;
    fail_read = fail_rw = fail_map = false; rw_opens = 0; logs.clear();
}
template <class F> static std::string fatal(F f) { try { f(); } catch (const std::runtime_error & e) { return e.what(); } return ""; }
static int count(const char * t) { int n = 0; for (size_t p = 0; (p = logs.find(t, p)) != std::string::npos; ++p) ++n; return n; }
int main() {
    // The value read on the board on 22/12.
    reset(0x800); fpga_ps_set_hpm_width();
    assert(page[0] == 0xA00 && rw_opens == 1 && count("action=write") == 1 && count("action=done") == 1);
    for (int w = 1; w < 1024; ++w) assert(page[w] == 0xABABABABU);
    // Already right: nothing is opened for writing.
    logs.clear(); rw_opens = 0; fpga_ps_set_hpm_width();
    assert(rw_opens == 0 && count("action=none") == 1);
    // Bits outside the field are kept.
    reset(0xFFFFF5FF); fpga_ps_set_hpm_width();
    assert(page[0] == 0xFFFFFAFF);
    // Unreadable: logged, not written. Refused open or map: fatal, and nothing leaks.
    reset(0x800); fail_read = true; fpga_ps_set_hpm_width();
    assert(count("action=unreadable") == 1 && page[0] == 0x800);
    reset(0x800); fail_rw = true; assert(fatal(fpga_ps_set_hpm_width).find("cannot be opened for writing") != std::string::npos);
    reset(0x800); fail_map = true; assert(fatal(fpga_ps_set_hpm_width).find("cannot be mapped for writing") != std::string::npos);
    assert(fds == 0 && maps == 0);
    // Read-back differs from the wanted field: fatal.
    reset(0x800);
    assert(fatal([] { fpga_ps_set_port_width("X", 0xFD615000ULL, 0x1U, 0x2U); }).find("stays at the wrong width") != std::string::npos);
    assert(fds == 0 && maps == 0);
    puts("PS port width: PASS");
}
'''.replace("@FUNCS@", FUNCS)

with tempfile.TemporaryDirectory() as tmp:
    src = pathlib.Path(tmp) / "t.cpp"
    exe = pathlib.Path(tmp) / "t"
    src.write_text(CPP, encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-Wall", "-fsanitize=address,undefined",
                    "-I", str(ROOT / "ggml/src/ggml-cpu"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
