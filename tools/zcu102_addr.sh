#!/bin/sh
# zcu102_addr.sh - địa chỉ vật lý, RAM và tài nguyên Linux của ZCU102.
# Chạy trên board:   sudo sh zcu102_addr.sh
# Kết quả:           zcu102_addr.md trong thư mục đang đứng (hoặc: sudo sh zcu102_addr.sh /tmp/ten_khac.md)
#
# Chỉ đọc /proc, /sys và device tree. Không mở /dev/mem, không ghi thanh ghi, không nạp bitstream.
# Chạy được với sh của Ubuntu lẫn BusyBox (PetaLinux); không cần python, dtc hay devmem.

OUT=${1:-zcu102_addr.md}
IOMEM=${IOMEM:-/proc/iomem}             # chỉ đổi khi thử script
DT=${DT:-/sys/firmware/devicetree/base} # chỉ đổi khi thử script
LC_ALL=C
export LC_ALL

: > "$OUT" || { echo "Không ghi được $OUT" >&2; exit 1; }
TMP=$(mktemp -d) || exit 1
trap 'rm -r "$TMP"' EXIT
exec 3>&1 > "$OUT"

have()  { command -v "$1" > /dev/null 2>&1; }
sec()   { printf '\n## %s\n\n' "$1"; echo "- $1" >&3; }
code()  { echo '```text'; cat; echo '```'; }
hex()   { printf '0x%x' "$1"; }
mib()   { echo $(( $1 / 1048576 )); }
dtstr() { [ -r "$1" ] && tr '\0' ' ' < "$1"; }
# Lệnh có thể thiếu hoặc bị cấm: in kết quả, hoặc nói rõ là không có.
try()   { "$@" 2>&1 || echo "(không đọc được: $*)"; }

# Các cell 32 bit big-endian của một property, dạng số hex không có 0x.
cells() {
    if have od; then od -An -v -tx1 "$1"; else hexdump -v -e '1/1 " %02x"' "$1"; fi 2>/dev/null |
        tr -d ' \n' | sed 's/......../& /g'
}
cell1() { [ -r "$1" ] && set -- $(cells "$1") && [ -n "$1" ] && echo $((0x$1)); }

# print_reg NODE PREFIX: giải mã "reg" theo #address-cells/#size-cells của node cha.
print_reg() {
    _pre=$2
    _ac=$(cell1 "${1%/*}/#address-cells"); _sc=$(cell1 "${1%/*}/#size-cells")
    _ac=${_ac:-2}; _sc=${_sc:-1}
    set -- $(cells "$1/reg")
    [ $((_ac + _sc)) -gt 0 ] || return
    while [ $# -ge $((_ac + _sc)) ]; do
        _a=0; _s=0
        _i=0; while [ $_i -lt "$_ac" ]; do _a=$(( (_a << 32) | 0x$1 )); shift; _i=$((_i + 1)); done
        _i=0; while [ $_i -lt "$_sc" ]; do _s=$(( (_s << 32) | 0x$1 )); shift; _i=$((_i + 1)); done
        if [ "$_s" -gt 0 ]; then
            printf '%s0x%010x - 0x%010x  size=0x%x (%s KiB)\n' "$_pre" "$_a" $((_a + _s - 1)) "$_s" $((_s / 1024))
        else
            printf '%s0x%010x  size=0\n' "$_pre" "$_a"
        fi
    done
}

# --- dữ liệu dùng chung ---
cat "$IOMEM" > "$TMP/iomem" 2>/dev/null
# Người dùng thường chỉ thấy địa chỉ 0.
if awk '$1 !~ /^0+-0+$/ { ok = 1 } END { exit !ok }' "$TMP/iomem"; then IOMEM_OK=1; else IOMEM_OK=0; fi
sed -n 's/^\([0-9a-f]*\)-\([0-9a-f]*\) : System RAM.*/\1 \2/p' "$TMP/iomem" > "$TMP/ram"

: > "$TMP/resv"
for n in "$DT"/reserved-memory/*/; do
    [ -r "${n}reg" ] || continue
    print_reg "${n%/}" "" | sed 's/^0x\([0-9a-f]*\) - 0x\([0-9a-f]*\) .*/\1 \2/; /size=0$/d' >> "$TMP/resv"
done

# overlap FILE START END: có dải nào trong FILE chạm [START, END] không
overlap() {
    while read -r _b _e; do
        [ $((0x$_b)) -le $(($3)) ] && [ $((0x$_e)) -ge $(($2)) ] && return 0
    done < "$1"
    return 1
}
# covered FILE START END: có một dải trong FILE phủ trọn [START, END] không
covered() {
    while read -r _b _e; do
        [ $((0x$_b)) -le $(($2)) ] && [ $((0x$_e)) -ge $(($3)) ] && return 0
    done < "$1"
    return 1
}

# ---------------------------------------------------------------- báo cáo
echo "Đang thu thập:" >&3
echo "# ZCU102: địa chỉ và bộ nhớ"
echo
echo "- Thời điểm: $(date)"
echo "- Kernel: $(uname -a)"
echo "- Người chạy: uid $(id -u)"
[ "$IOMEM_OK" = 1 ] || {
    echo "- **CẢNH BÁO: không đọc được địa chỉ thật trong /proc/iomem. Chạy lại bằng sudo; mọi kết luận về RAM bên dưới không dùng được.**"
    echo "CẢNH BÁO: cần chạy bằng sudo, /proc/iomem đang bị che địa chỉ." >&3
}

sec "1. Board và hệ điều hành"
{
    echo "model:      $(dtstr "$DT/model")"
    echo "compatible: $(dtstr "$DT/compatible")"
    for f in /sys/devices/soc0/machine /sys/devices/soc0/family /sys/devices/soc0/revision /sys/devices/soc0/soc_id; do
        [ -r "$f" ] && echo "$f: $(cat "$f")"
    done
    grep -E '^(PRETTY_NAME|NAME|VERSION)=' /etc/os-release 2>/dev/null
    echo "CPU online: $(cat /sys/devices/system/cpu/online 2>/dev/null)"
    grep -m1 'CPU part' /proc/cpuinfo
    grep -m1 'Features' /proc/cpuinfo
    for f in cpuinfo_max_freq scaling_cur_freq scaling_governor; do
        [ -r /sys/devices/system/cpu/cpu0/cpufreq/$f ] && echo "$f: $(cat /sys/devices/system/cpu/cpu0/cpufreq/$f)"
    done
    echo "page size: $(getconf PAGESIZE 2>/dev/null)"
    echo "cmdline: $(cat /proc/cmdline)"
} | code

sec "2. Đối chiếu với địa chỉ host KR260 đang dùng"
echo "Dải host cần, lấy từ \`fpga_host.cpp\`. \`System RAM\` nghĩa là Linux đang dùng vùng đó: FPGA ghi vào sẽ hỏng hệ thống."
echo
echo "| Vùng | Dải địa chỉ | Tình trạng trên board này |"
echo "|---|---|---|"
check() { # TÊN START END LOẠI(ddr|mmio)
    if [ "$IOMEM_OK" != 1 ]; then st="không kết luận được, cần sudo"
    elif overlap "$TMP/ram" "$2" "$3"; then
        if [ "$4" = ddr ]; then st="**Đang là System RAM, phải dành riêng trước khi dùng**"; else st="**Trùng System RAM**"; fi
        overlap "$TMP/resv" "$2" "$3" && st="$st (có reserved-memory chạm vào dải này, xem mục 5)"
    elif [ "$4" = ddr ] && covered "$TMP/resv" "$2" "$3"; then st="Đã dành riêng trong device tree"
    elif [ "$4" = ddr ] && overlap "$TMP/resv" "$2" "$3"; then st="**Chỉ dành riêng một phần, xem mục 5**"
    elif [ "$4" = ddr ]; then st="**Không phải System RAM và cũng không thấy dành riêng; chưa chắc có DDR ở đây, xem mục 4**"
    else st="Không trùng System RAM"; fi
    uio=""
    for m in /sys/class/uio/uio*/maps/map*; do
        [ -r "$m/addr" ] || continue
        a=$(($(cat "$m/addr"))); s=$(($(cat "$m/size")))
        if [ "$s" -gt 0 ] && [ "$a" -le $(($2)) ] && [ $((a + s - 1)) -ge $(($3)) ]; then
            u=${m#/sys/class/uio/}; uio="$uio ${u%%/*}"
        fi
    done
    printf '| %s | `0x%x`-`0x%x` | %s; UIO:%s |\n' "$1" $(($2)) $(($3)) "$st" "${uio:- không có}"
}
check "DDR cho FPGA, cả vùng 2 GiB"          0x800000000 0x87fffffff ddr
check "DDR host thực sự map (720 MiB)"       0x800000000 0x82cffffff ddr
check "MY_IP: thanh ghi và bộ nhớ (HPM0)"    0xa0000000  0xa044ffff  mmio
check "Weight cổng 2 (HPM1)"                 0xb0100000  0xb013ffff  mmio
check "ZDMA FPD kênh 0"                      0xfd500000  0xfd500fff  mmio
check "ZDMA FPD kênh 1"                      0xfd510000  0xfd510fff  mmio
check "ZDMA FPD kênh 2"                      0xfd520000  0xfd520fff  mmio
check "FPD_SLCR AFI_FS (độ rộng HPM0/HPM1)"  0xfd615000  0xfd615fff  mmio

sec "3. RAM Linux đang quản lý"
echo "Các dải \`System RAM\` trong /proc/iomem:"
echo
{
    total=0
    while read -r b e; do
        s=$((0x$e - 0x$b + 1)); total=$((total + s))
        printf '0x%010x - 0x%010x  %6s MiB\n' $((0x$b)) $((0x$e)) "$(mib $s)"
    done < "$TMP/ram"
    echo "Tổng: $(mib $total) MiB"
} | code
echo
{ try free -m; echo; cat /proc/meminfo; echo; echo "--- swap"; cat /proc/swaps; } | code

sec "4. RAM vật lý khai báo trong device tree"
echo "Đây là DDR mà boot loader báo cho kernel, trước khi trừ phần dành riêng."
echo
for n in "$DT"/memory "$DT"/memory@*; do
    [ -r "$n/reg" ] && { echo "/${n##*/}"; print_reg "$n" "    "; }
done | code
echo
echo "Dòng kernel in ra lúc khởi động:"
echo
{ dmesg 2>/dev/null | grep -iE 'memory:|node +0:|zone|reserved mem|cma|DMA32|early memory|Machine model' || echo "(dmesg không còn hoặc bị cấm)"; } | head -60 | code

sec "5. Vùng dành riêng (reserved-memory, CMA)"
{
    found=0
    for n in "$DT"/reserved-memory/*/; do
        [ -d "$n" ] || continue
        n=${n%/}; found=1
        echo "${n##*/}: compatible=$(dtstr "$n/compatible") status=$(dtstr "$n/status")"
        [ -r "$n/reg" ]  && print_reg "$n" "    "
        [ -r "$n/size" ] && echo "    size (cấp phát động, cells) = $(cells "$n/size")"
        for p in no-map reusable linux,cma-default; do [ -e "$n/$p" ] && echo "    $p"; done
    done
    [ $found = 1 ] || echo "(device tree không có reserved-memory)"
    echo
    grep -i cma /proc/meminfo
    for f in /sys/kernel/debug/memblock/memory /sys/kernel/debug/memblock/reserved; do
        [ -r "$f" ] && { echo; echo "--- $f"; cat "$f"; }
    done
} | code

sec "6. Cửa sổ địa chỉ từ PS sang PL"
echo "Các cửa sổ này cố định trong chip ZynqMP. Cột cuối là thứ Linux đã đăng ký trong từng cửa sổ (/proc/iomem)."
echo
echo "| Cổng | Dải địa chỉ | Đã đăng ký |"
echo "|---|---|---|"
sed -n 's/^ *\([0-9a-f]*\)-\([0-9a-f]*\) : \(.*\)/\1 \2 \3/p' "$TMP/iomem" > "$TMP/all"
win() {
    r=$(while read -r b e name; do
        [ $((0x$b)) -ge $(($2)) ] && [ $((0x$e)) -le $(($3)) ] && printf '`%s-%s` %s<br>' "$b" "$e" "$name"
    done < "$TMP/all")
    printf '| %s | `0x%x`-`0x%x` | %s |\n' "$1" $(($2)) $(($3)) "${r:-trống}"
}
win "HPM0_LPD"            0x80000000   0x9fffffff
win "HPM0_FPD"            0xa0000000   0xafffffff
win "HPM1_FPD"            0xb0000000   0xbfffffff
win "HPM0_FPD (4 GiB)"    0x400000000  0x4ffffffff
win "HPM1_FPD (4 GiB)"    0x500000000  0x5ffffffff
win "HPM0_FPD (224 GiB)"  0x1000000000 0x47ffffffff
win "HPM1_FPD (224 GiB)"  0x4800000000 0x7fffffffff

sec "7. UIO"
{
    ls -l /dev/uio* /dev/mem 2>&1
    for u in /sys/class/uio/uio*; do
        [ -d "$u" ] || continue
        echo; echo "${u##*/}  name=$(cat "$u/name")"
        for m in "$u"/maps/map*; do
            [ -r "$m/addr" ] && echo "    ${m##*/} addr=$(cat "$m/addr") size=$(cat "$m/size") offset=$(cat "$m/offset")"
        done
    done
    echo; echo "--- module uio"; lsmod 2>/dev/null | grep -i uio || echo "(không có module uio; có thể đã build thẳng vào kernel, xem mục 10)"
} | code

sec "8. Device tree: PL, DMA và các node có reg"
echo "Node con của bus dùng \`ranges\` dịch địa chỉ có thể lệch với địa chỉ vật lý; khi khác nhau, tin /proc/iomem."
echo
find "$DT/" -name reg 2>/dev/null | sort > "$TMP/regs"
while read -r r; do
    n=${r%/reg}; p=${n#"$DT"}; p=/${p#/}
    case $p in /cpus/*|/firmware/*|*/nvmem*|*/partition*|*/i2c@*/*|*/spi@*/*|*/ethernet*/*) continue ;; esac
    st=$(dtstr "$n/status")
    echo "$p  [${st:-okay}]  $(dtstr "$n/compatible")"
    print_reg "$n" "    "
done < "$TMP/regs" | code

sec "9. Bản đồ địa chỉ đầy đủ: /proc/iomem"
code < "$TMP/iomem"

sec "10. FPGA, DMA, ngắt và cấu hình kernel"
{
    for f in /sys/class/fpga_manager/*; do
        [ -d "$f" ] && echo "${f##*/}: name=$(cat "$f/name" 2>/dev/null) state=$(cat "$f/state" 2>/dev/null) flags=$(cat "$f/flags" 2>/dev/null)"
    done
    echo "--- /lib/firmware (bit, bin, dtbo)"
    find /lib/firmware -maxdepth 3 \( -name '*.bit' -o -name '*.bin' -o -name '*.dtbo' \) 2>/dev/null | grep -iE 'bit$|dtbo$|xilinx|wrapper' | head -30
    echo "--- overlay đang nạp"
    ls /sys/kernel/config/device-tree/overlays 2>&1
    echo "--- kênh DMA của kernel"
    for d in /sys/class/dma/*; do [ -e "$d" ] && echo "${d##*/} -> $(readlink -f "$d/device" 2>/dev/null) in_use=$(cat "$d/in_use" 2>/dev/null)"; done
    echo "--- ngắt liên quan"
    grep -iE 'uio|dma|fpga|axi|pl' /proc/interrupts
    echo "--- clock PL"
    grep -E 'pl[0-3]' /sys/kernel/debug/clk/clk_summary 2>/dev/null || echo "(không đọc được clk_summary)"
    echo "--- cấu hình kernel"
    cfg='CONFIG_(DEVMEM|STRICT_DEVMEM|IO_STRICT_DEVMEM|UIO|UIO_PDRV_GENIRQ|UIO_DMEM_GENIRQ|CMA|CMA_SIZE_MBYTES|DMA_CMA|FPGA|FPGA_MGR_ZYNQMP_FPGA|OF_OVERLAY|OF_CONFIGFS|XILINX_ZYNQMP_DMA|ARM64_4K_PAGES)='
    if [ -r /proc/config.gz ]; then zcat /proc/config.gz | grep -E "$cfg"
    elif [ -r "/boot/config-$(uname -r)" ]; then grep -E "$cfg" "/boot/config-$(uname -r)"
    else echo "(không có /proc/config.gz lẫn /boot/config)"; fi
} | code

sec "11. Tiến trình đang giữ UIO hoặc /dev/mem"
{
    any=0
    for p in /proc/[0-9]*; do
        if ls -l "$p/fd" 2>/dev/null | grep -qE '/dev/(uio|mem$)' || grep -qsE '/dev/(uio|mem$)' "$p/maps"; then
            any=1; echo "${p#/proc/} $(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
            grep -sE '/dev/(uio|mem$)' "$p/maps"
        fi
    done
    [ $any = 1 ] || echo "(không có)"
} | code

sec "12. Ổ đĩa và công cụ build"
{
    df -h 2>/dev/null; echo
    for t in gcc g++ cmake make git python3; do
        if have $t; then echo "$t: $($t --version 2>&1 | head -1)"; else echo "$t: KHÔNG CÓ"; fi
    done
    echo "glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null)"
} | code

echo "Xong. Kết quả: $OUT" >&3
