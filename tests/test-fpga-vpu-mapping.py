#!/usr/bin/env python3
"""VPU mapping: the real functions of fpga_host.cpp run against fake /sys/class/uio trees, open and mmap.

ZCU102 has no MY_IP UIO node, so the IP is mapped through /dev/mem there. A board with the node (KR260) keeps the
UIO path, and a wrong MY_IP node (too small, other address) or FPGA_VPU_UIO still stops the host."""
import os
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "ggml/src/ggml-cpu/fpga_host.cpp").read_text(encoding="utf-8")


def definition(signature, end="\n}\n"):
    start = SOURCE.index(signature)
    while SOURCE.find(";", start) < SOURCE.index("{", start) and end == "\n}\n":  # skip forward declarations
        start = SOURCE.index(signature, start + 1)
    return SOURCE[start:SOURCE.index(end, start) + len(end)]


def declaration(name):
    """The one-line definition of a macro, constant, type name or global."""
    found = re.findall(rf"^(?:#define {name} .*|(?:static|typedef) [^\n=(;]*\b{name}\b\s*(?:=[^\n;]*)?;.*)$",
                       SOURCE, re.M)
    assert len(found) == 1, (name, found)
    return found[0] + "\n"


DECLS = "".join(
    [declaration(n) for n in ("U32", "REG_BASE_PHYS", "DMA_BASE_PHYS", "DDR_BASE_PHYS", "DDR_REGION_SIZE",
                              "SPU_SCRATCH_END", "DDR_REQUIRED_BYTES", "VPU_MAP_BYTES")]
    + [definition("struct dma_ctrl {", "\n};\n"), definition("enum class fpga_mapping_kind", "\n};\n")]
    + [declaration(n) for n in ("g_dma", "g_vpu", "g_ddr", "g_dma_map_base", "g_vpu_map_base", "g_ddr_map_base",
                                "g_dma_map_size", "g_vpu_map_size", "g_ddr_map_size", "g_ddr_advertised_size",
                                "g_ddr_requested_map_size", "g_dma_map_source", "g_vpu_map_source",
                                "g_ddr_map_source", "g_ddr_mapping_kind")])

FUNCS = "\n".join(definition(s) for s in (
    "static bool read_text_file(", "static bool read_uio_map0_u64(", "static bool parse_uio_map_size(",
    "static bool parse_uio_map_addr(", "static bool parse_uio_map_offset(", "static bool uio_name_from_dev_path(",
    "static bool find_uio_device(", "static bool find_uio_device_by_addr(", "static bool find_uio_device_from_ref(",
    "static bool map_uio_region(", "static bool fpga_vpu_uio_present(", "static void fpga_map_vpu_devmem(",
    "static bool map_registers_dma_ddr(", "static void fpga_env_info_log("))

CPP = r'''
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
@DECLS@
static_assert(REG_BASE_PHYS == 0xA0000000LL && VPU_MAP_BYTES == 0x450000, "IP window");

static std::string logs;
static std::string fmt_text(const char * f, va_list ap) { char b[1024]; vsnprintf(b, sizeof(b), f, ap); return b; }
static void fpga_log_line(bool, const char * tag, bool, const char * f, ...) {
    va_list ap; va_start(ap, f); logs += std::string("[") + tag + "] " + fmt_text(f, ap) + "\n"; va_end(ap);
}
#define LOGE(fmt, ...) fpga_log_line(true, "ERROR", true, fmt, ##__VA_ARGS__)
[[noreturn]] static void fpga_fatal(const char * f, ...) {
    va_list ap; va_start(ap, f); std::string t = fmt_text(f, ap); va_end(ap); throw std::runtime_error(t);
}
static void fpga_ddr_claim_exclusive() {}
static bool fpga_ddr_iomem_preflight() { return true; }

struct open_call { std::string path; int flags; };
struct map_call { std::string path; size_t len; int prot; int flags; off_t off; void * ptr; };
static std::string root;                 // the fake "/" of the board under test
static std::vector<open_call> opens;     // every attempt
static std::vector<map_call> maps;       // every successful mmap
static std::map<int, std::string> fds;   // descriptors still open
static int next_fd, bad_closes, map_tries;
static bool fail_devmem_open, fail_devmem_mmap;
alignas(4096) static uint8_t arena[8][4096];  // one address per mapping; nothing is read from it

static DIR * fake_opendir(const char * p) { return opendir((root + p).c_str()); }
static FILE * fake_fopen(const char * p, const char * m) { return fopen((root + p).c_str(), m); }
static int fake_open(const char * p, int flags) {
    opens.push_back({p, flags});
    if (fail_devmem_open && !strcmp(p, "/dev/mem")) { errno = EPERM; return -1; }
    fds[next_fd] = p;
    return next_fd++;
}
static int fake_close(int fd) { bad_closes += fds.erase(fd) ? 0 : 1; return 0; }
static void * fake_mmap(void *, size_t len, int prot, int flags, int fd, off_t off) {
    const std::string path = fds.count(fd) ? fds[fd] : "(not open)";
    ++map_tries;
    if (fail_devmem_mmap && path == "/dev/mem") { errno = ENOMEM; return MAP_FAILED; }
    void * const ptr = arena[maps.size()];
    maps.push_back({path, len, prot, flags, off, ptr});
    return ptr;
}
#define opendir fake_opendir
#define fopen fake_fopen
#define open fake_open
#define close fake_close
#define mmap fake_mmap
@FUNCS@
static const char * current;
static int bad_checks, failed_cases;
#define CHECK(x) do { if (!(x)) { printf("    %s: not met: %s\n", current, #x); ++bad_checks; } } while (0)

static void start(const char * name, const char * tree) {
    current = name; root = tree;
    opens.clear(); maps.clear(); fds.clear(); logs.clear();
    next_fd = 100; bad_checks = bad_closes = map_tries = 0;
    fail_devmem_open = fail_devmem_mmap = false;
    unsetenv("FPGA_VPU_UIO"); unsetenv("FPGA_DMA_UIO"); unsetenv("FPGA_DDR_UIO");
    g_dma = nullptr; g_vpu = nullptr; g_ddr = nullptr;
    g_dma_map_base = g_vpu_map_base = g_ddr_map_base = nullptr;
    g_dma_map_size = g_vpu_map_size = g_ddr_map_size = g_ddr_advertised_size = 0;
    g_dma_map_source.clear(); g_vpu_map_source.clear(); g_ddr_map_source.clear();
    g_ddr_mapping_kind = fpga_mapping_kind::UNKNOWN;
}
static void finish() {
    CHECK(fds.empty() && bad_closes == 0);
    printf("  case %s: %s\n", current, bad_checks ? "FAIL" : "PASS");
    failed_cases += bad_checks != 0;
}
// The mapping step and then the ENV_INFO line, as in fpga_init. Returns the fatal message, "" if none.
static std::string run() {
    try {
        CHECK(map_registers_dma_ddr());
        fpga_env_info_log();
    } catch (const std::runtime_error & e) { return e.what(); }
    return "";
}
static bool has(const std::string & text, const char * part) { return text.find(part) != std::string::npos; }
static int opened(const char * path) { int n = 0; for (const auto & o : opens) n += o.path == path; return n; }
static map_call mapped(const char * path) {
    for (const auto & m : maps) if (m.path == path) return m;
    return {"", 0, 0, 0, 0, nullptr};
}

int main(int argc, char ** argv) {
    assert(argc == 5);
    const char * const zcu102 = argv[1], * const kr260 = argv[2], * const kr260_small = argv[3],
               * const kr260_moved = argv[4];
    const int rw = PROT_READ | PROT_WRITE;
    {
        start("1 ZCU102 without a MY_IP UIO", zcu102);
        CHECK(run() == "");
        CHECK(opened("/dev/mem") == 1);
        for (const auto & o : opens) {
            if (o.path != "/dev/mem") continue;
            CHECK((o.flags & O_ACCMODE) == O_RDWR && (o.flags & O_SYNC) == O_SYNC && (o.flags & O_CLOEXEC));
        }
        const map_call ip = mapped("/dev/mem");
        CHECK(ip.len == 0x450000 && ip.prot == rw && ip.flags == MAP_SHARED && ip.off == 0xA0000000);
        CHECK(g_vpu == ip.ptr && g_vpu_map_size == 0x450000);
        CHECK(maps.size() == 3 && g_dma == mapped("/dev/uio4").ptr && g_ddr == mapped("/dev/uio13").ptr);
        CHECK(has(logs, "[ENV_INFO] vpu_uio=/dev/mem vpu_map_size=na vpu_mapped=0x450000"));
        finish();
    }
    {
        start("2 KR260 with its MY_IP UIO", kr260);
        CHECK(run() == "");
        CHECK(opened("/dev/mem") == 0);
        const map_call ip = mapped("/dev/uio12");
        CHECK(ip.len == 0x450000 && ip.prot == rw && ip.flags == MAP_SHARED && ip.off == 0);
        CHECK(g_vpu == ip.ptr && g_vpu_map_source == "/dev/uio12(MY_IP,O_SYNC)");
        CHECK(has(logs, "[ENV_INFO] vpu_uio=/dev/uio12 vpu_map_size=0x10000000 vpu_mapped=0x450000"));
        finish();
    }
    {
        start("3 KR260 with a MY_IP UIO that is too small", kr260_small);
        CHECK(has(run(), "Required UIO MY_IP mapping failed"));
        CHECK(has(logs, "is too small"));
        CHECK(opened("/dev/mem") == 0 && map_tries == 1);
        finish();
    }
    {
        start("4 ZCU102 with FPGA_VPU_UIO naming the CGRA", zcu102);
        setenv("FPGA_VPU_UIO", "/dev/uio12", 1);
        CHECK(has(run(), "Required UIO MY_IP mapping failed"));
        CHECK(has(logs, "does not match required resource"));
        CHECK(opened("/dev/mem") == 0 && map_tries == 1);
        finish();
    }
    {
        start("5 ZCU102 with /dev/mem refused", zcu102);
        fail_devmem_open = true;
        const std::string error = run();
        CHECK(has(error, "errno=1 (") && has(error, "run with sudo"));
        CHECK(opened("/dev/mem") == 1 && map_tries == 1);
        finish();
    }
    {
        start("6 ZCU102 with a failing /dev/mem mmap", zcu102);
        fail_devmem_mmap = true;
        CHECK(has(run(), "mmap /dev/mem for MY_IP"));
        CHECK(opened("/dev/mem") == 1 && map_tries == 2);
        finish();
    }
    {
        start("7 KR260 with its MY_IP UIO at another address", kr260_moved);
        CHECK(has(run(), "Required UIO MY_IP mapping failed"));
        CHECK(opened("/dev/mem") == 0 && map_tries == 1 && mapped("/dev/uio4").ptr);  // the one mmap is ZDMA
        finish();
    }
    printf("VPU mapping: %s\n", failed_cases ? "FAIL" : "PASS");
    return failed_cases != 0;
}
'''.replace("@DECLS@", DECLS).replace("@FUNCS@", FUNCS)

# The boards differ only in uio12. ZCU102 values: zcu102_addr.md, section 7.
AXI_PMON = [("axi-pmon", addr, 0x10000) for addr in (0xffa00000, 0xfd0b0000, 0xfd490000, 0xffa10000)]
ZDMA = [("dma-controller", 0xfd500000 + 0x10000 * i, 0x1000) for i in range(8)]
DDR_HIGH = ("ddr_high", 0x800000000, 0x80000000)


def board(root, uio12):
    """Writes the sysfs tree of one board; the list order is the uio number."""
    for number, (name, addr, size) in enumerate(AXI_PMON + ZDMA + [uio12, DDR_HIGH]):
        device = root / f"sys/class/uio/uio{number}"
        (device / "maps/map0").mkdir(parents=True)
        (device / "name").write_text(name + "\n")
        for field, value in (("addr", f"0x{addr:016x}"), ("size", f"0x{size:016x}"), ("offset", "0x0")):
            (device / "maps/map0" / field).write_text(value + "\n")
    return str(root)


with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    boards = [board(tmp / "zcu102", ("CGRA", 0x400000000, 0x100000000)),
              board(tmp / "kr260", ("MY_IP", 0xa0000000, 0x10000000)),
              board(tmp / "kr260_small", ("MY_IP", 0xa0000000, 0x10000)),
              board(tmp / "kr260_moved", ("MY_IP", 0xb0000000, 0x10000000))]
    (tmp / "t.cpp").write_text(CPP, encoding="utf-8")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-Wall", "-fsanitize=address,undefined",
                    str(tmp / "t.cpp"), "-o", str(tmp / "t")], check=True)
    subprocess.run([str(tmp / "t"), *boards], check=True)
