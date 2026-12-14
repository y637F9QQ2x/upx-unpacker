#!/bin/bash
# Build the opt-in real-UPX corpus described by tests/corpus/manifest.json (documentation of its
# provenance; since 1.0.1 the packed files are not distributed with the repository, although
# release 1.0.0 included them, see ../PROVENANCE.md).
#
# Requirements (Ubuntu): gcc with -m32 multilib, aarch64-linux-gnu-gcc, powerpc64-linux-gnu-gcc,
# clang + lld (llvm-windres, llvm-dlltool) and the official UPX release binaries
# upx-3.96, upx-4.2.4 and upx-5.3.1 (amd64_linux builds) in $UPX_DIR.
#
#   UPX_DIR=/path/to/upx-binaries OUT=/tmp/upx-corpus bash build.sh
#
# The script writes orig/, packed/, ref/ (upx -d output) and manifest.tsv to $OUT.
set -u
LAB=$(cd "$(dirname "$0")" && pwd)
W=${OUT:-/tmp/upx-corpus}
BIN=${UPX_DIR:?set UPX_DIR to the directory holding upx-3.96, upx-4.2.4 and upx-5.3.1}
mkdir -p $W/src $W/orig
cd $W/src
python3 - <<'ICON'
import struct
images = []
for size, colour in ((16, (0, 0, 255, 255)), (8, (0, 255, 0, 255))):
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, size * size * 4, 0, 0, 0, 0)
    images.append((size, header + bytes(colour) * (size * size) + bytes(4 * size)))
out = struct.pack("<HHH", 0, 1, len(images))
offset = 6 + 16 * len(images)
for size, data in images:
    out += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(data), offset)
    offset += len(data)
out += b"".join(data for _, data in images)
open("icon.ico", "wb").write(out)
ICON

python3 $LAB/gen_sources.py 22 11 0 > gen_libc.c
python3 $LAB/gen_sources.py 16 12 1 > gen_free.c
python3 $LAB/gen_sources.py 18 13 1 1 > gen_dll.c
python3 $LAB/gen_sources.py 14 14 1 > gen_win.c

cat > main_libc.c <<'EOF'
#include <stdio.h>
int run_all(int);
int main(int argc, char **argv) { printf("hello %d\n", run_all(argc)); return 0; }
EOF
cat > main_free.c <<'EOF'
extern volatile int sink;
int run_all(int);
void _start(void) { sink = run_all(5); for (;;) { } }
EOF
cat > lib_so.c <<'EOF'
int run_all(int);
static int initialized;
__attribute__((constructor)) static void lib_init(void) { initialized = 1; }
int lib_entry(int x) { return run_all(x) + initialized; }
EOF

# ---------------- Linux (glibc) ----------------
gcc -O1 -o $W/orig/amd64_pie main_libc.c gen_libc.c
gcc -O1 -no-pie -o $W/orig/amd64_exec main_libc.c gen_libc.c
gcc -O1 -no-pie -Wl,-z,noseparate-code -o $W/orig/amd64_nosep main_libc.c gen_libc.c
gcc -O1 -shared -fPIC -o $W/orig/amd64_lib.so lib_so.c gen_libc.c
gcc -O1 -m32 -no-pie -o $W/orig/i386_exec main_libc.c gen_libc.c
gcc -O1 -m32 -o $W/orig/i386_pie main_libc.c gen_libc.c
gcc -O1 -m32 -shared -fPIC -o $W/orig/i386_lib.so lib_so.c gen_libc.c
aarch64-linux-gnu-gcc -O1 -no-pie -o $W/orig/arm64_exec main_libc.c gen_libc.c
aarch64-linux-gnu-gcc -O1 -o $W/orig/arm64_pie main_libc.c gen_libc.c
powerpc64-linux-gnu-gcc -O1 -no-pie -o $W/orig/ppc64_exec main_libc.c gen_libc.c

# ---------------- Linux (freestanding, clang + lld) ----------------
FREE="-O1 -nostdlib -static -ffreestanding -fno-stack-protector -fuse-ld=lld -Wl,-e,_start"
clang --target=armv7a-linux-gnueabi $FREE -o $W/orig/arm_exec main_free.c gen_free.c
clang --target=armebv7a-linux-gnueabi $FREE -o $W/orig/armeb_exec main_free.c gen_free.c
clang --target=powerpc-linux-gnu $FREE -o $W/orig/ppc32_exec main_free.c gen_free.c
clang --target=powerpc64le-linux-gnu $FREE -o $W/orig/ppc64le_exec main_free.c gen_free.c
clang --target=mips-linux-gnu $FREE -o $W/orig/mips_exec main_free.c gen_free.c
clang --target=mipsel-linux-gnu $FREE -o $W/orig/mipsel_exec main_free.c gen_free.c

# ---------------- Windows ----------------
cat > app.manifest <<'EOF'
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"><assemblyIdentity name="upx.corpus.sample" version="1.0.0.0" type="win32"/></assembly>
EOF
cat > res.rc <<'EOF'
1 ICON "icon.ico"
1 24 "app.manifest"
1 VERSIONINFO
FILEVERSION 1,2,3,4
PRODUCTVERSION 1,2,3,4
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "UPX corpus"
      VALUE "FileDescription", "Sample for unpacker tests"
      VALUE "FileVersion", "1.2.3.4"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
STRINGTABLE
BEGIN
  1 "first string resource"
  2 "second string resource"
END
7 RCDATA
BEGIN
  "raw resource data block that will be compressed by UPX", 0x1234, 0x5678
END
EOF
cat > main_win.c <<'EOF'
__declspec(dllimport) void __stdcall ExitProcess(unsigned);
__declspec(dllimport) void *__stdcall GetModuleHandleA(const char *);
__declspec(dllimport) unsigned __stdcall GetTickCount(void);
__declspec(dllimport) int __stdcall MessageBoxA(void *, const char *, const char *, unsigned);
__declspec(dllimport) int __stdcall WSAStartup(unsigned short, void *);
__declspec(dllimport) int __stdcall closesocket(unsigned long);
int run_all(int);
volatile int keep;
void __stdcall start(void) {
    keep = run_all((int)GetTickCount());
    if (keep == 12345) { MessageBoxA(0, "x", "y", 0); WSAStartup(2, 0); closesocket(0); }
    GetModuleHandleA(0);
    ExitProcess((unsigned)keep);
}
EOF
cat > dll_win.c <<'EOF'
__declspec(dllimport) unsigned __stdcall GetTickCount(void);
int run_all(int);
__declspec(dllexport) int exported_entry(int x) { return run_all(x) + (int)GetTickCount(); }
__declspec(dllexport) int exported_second(int x) { return x * 3; }
int __stdcall DllMainCRTStartup(void *h, unsigned reason, void *r) { return 1; }
EOF
cat > kernel32.def <<'EOF'
LIBRARY KERNEL32.dll
EXPORTS
ExitProcess
GetModuleHandleA
GetTickCount @39 NONAME
EOF
cat > user32.def <<'EOF'
LIBRARY USER32.dll
EXPORTS
MessageBoxA
EOF
cat > ws2_32.def <<'EOF'
LIBRARY WS2_32.dll
EXPORTS
WSAStartup @115 NONAME
closesocket @3 NONAME
EOF

mk_implibs() { # $1 = machine, $2 = dir, $3 = kill-at flag
    mkdir -p $2
    for d in kernel32 user32 ws2_32; do llvm-dlltool-21 -m $1 -d $d.def -l $2/lib$d.a $3; done
}
mk_implibs i386 lib32 -k
mk_implibs i386:x86-64 lib64 ""
mk_implibs arm64 libarm64 ""

llvm-windres-21 --target=pe-i386 -O coff -i res.rc -o res32.o
llvm-windres-21 --target=pe-x86-64 -O coff -i res.rc -o res64.o
llvm-windres-21 --target=aarch64-w64-mingw32 -O coff -i res.rc -o resarm64.o 2>/dev/null || true

WIN="-O1 -nostdlib -ffreestanding -fno-stack-protector -fuse-ld=lld"
clang --target=i686-w64-windows-gnu $WIN -Wl,--dynamicbase -Wl,-e,_start@0 -o $W/orig/w32_exe.exe main_win.c gen_win.c res32.o -Llib32 -lkernel32 -luser32 -lws2_32
clang --target=i686-w64-windows-gnu $WIN -Wl,--disable-dynamicbase -Wl,-e,_start@0 -o $W/orig/w32_fixed.exe main_win.c gen_win.c -Llib32 -lkernel32 -luser32 -lws2_32
clang --target=i686-w64-windows-gnu $WIN -shared -Wl,-e,_DllMainCRTStartup@12 -o $W/orig/w32_dll.dll dll_win.c gen_dll.c res32.o -Llib32 -lkernel32
clang --target=x86_64-w64-windows-gnu $WIN -Wl,--dynamicbase -Wl,-e,start -o $W/orig/w64_exe.exe main_win.c gen_win.c res64.o -Llib64 -lkernel32 -luser32 -lws2_32
clang --target=x86_64-w64-windows-gnu $WIN -shared -Wl,-e,DllMainCRTStartup -o $W/orig/w64_dll.dll dll_win.c gen_dll.c res64.o -Llib64 -lkernel32
if [ -f resarm64.o ]; then ARMRES=resarm64.o; else ARMRES=""; fi
clang --target=aarch64-w64-windows-gnu $WIN -Wl,--dynamicbase -Wl,-e,start -o $W/orig/warm64_exe.exe main_win.c gen_win.c $ARMRES -Llibarm64 -lkernel32 -luser32 -lws2_32


cd $W/src
FREE="-O1 -nostdlib -static -ffreestanding -fno-stack-protector -fuse-ld=lld -Wl,-e,_start"
clang --target=riscv64-linux-gnu $FREE -o $W/orig/riscv64_exec main_free.c gen_free.c
cat > lib_arr.c <<'EOF'
int run_all(int);
static int initialized;
__attribute__((constructor)) static void lib_init(void) { initialized = 7; }
int lib_entry(int x) { return run_all(x) + initialized; }
EOF
SO="-O1 -shared -fPIC -nostdlib -ffreestanding -fno-stack-protector -fuse-ld=lld"
clang --target=x86_64-linux-gnu $SO -o $W/orig/amd64_arr.so lib_arr.c gen_free.c
clang --target=i686-linux-gnu $SO -o $W/orig/i386_arr.so lib_arr.c gen_free.c
clang --target=aarch64-linux-gnu $SO -o $W/orig/arm64_arr.so lib_arr.c gen_free.c
cat > fwd.def <<'EOF'
EXPORTS
exported_entry
exported_second
forwarded_tick = KERNEL32.GetTickCount
EOF
WIN="-O1 -nostdlib -ffreestanding -fno-stack-protector -fuse-ld=lld"
clang --target=i686-w64-windows-gnu $WIN -shared -Wl,-e,_DllMainCRTStartup@12 -o $W/orig/w32_fwd.dll dll_win.c gen_dll.c fwd.def -Llib32 -lkernel32 2>&1 | grep -v Resolving | head -5
cp $W/orig/w32_exe.exe $W/orig/w32_ovl.exe && printf 'OVERLAY-DATA-%.0s' $(seq 1 64) >> $W/orig/w32_ovl.exe


mkdir -p $W/packed $W/ref
LOG=$W/manifest.tsv
: > $LOG
pack() { # name ver tag opts...
    local name=$1 ver=$2 tag=$3; shift 3
    local out=$W/packed/${name}__${ver}__${tag}
    rm -f "$out"
    if timeout 300 $BIN/upx-$ver -q "$@" -o "$out" "$W/orig/$name" > /tmp/upx.log 2>&1; then
        local ref=$W/ref/${name}__${ver}__${tag}
        rm -f "$ref"
        if timeout 120 $BIN/upx-$ver -q -d -o "$ref" "$out" > /tmp/upxd.log 2>&1; then
            printf '%s\t%s\t%s\tok\t%s\n' "$name" "$ver" "$tag" "$*" >> $LOG
        else
            printf '%s\t%s\t%s\tnodecomp\t%s\t%s\n' "$name" "$ver" "$tag" "$*" "$(tr '\n' ' ' < /tmp/upxd.log | cut -c1-300)" >> $LOG
        fi
    else
        printf '%s\t%s\t%s\tfail\t%s\t%s\n' "$name" "$ver" "$tag" "$*" "$(tr '\n' ' ' < /tmp/upx.log | cut -c200-500)" >> $LOG
        rm -f "$out"
    fi
}

pack amd64_exec 5.3.1 nrv2d --nrv2d -1
pack amd64_exec 4.2.4 lzma --lzma
pack amd64_exec 3.96 def
pack amd64_pie 5.3.1 def
pack amd64_nosep 4.2.4 nrv2b --nrv2b -9
pack amd64_lib.so 5.3.1 def
pack i386_exec 5.3.1 def
pack i386_exec 4.2.4 nrv2d --nrv2d -1
pack i386_exec 5.3.1 lclp --lzma --crp-lzma-lc=6 --crp-lzma-lp=1
pack i386_lib.so 4.2.4 def
pack arm_exec 5.3.1 def
pack armeb_exec 5.3.1 f51 --filter=0x51
pack arm64_exec 5.3.1 nrv2d --nrv2d -1
pack arm64_exec 5.3.1 f53 --filter=0x53
pack ppc32_exec 5.3.1 fd0 --filter=0xd0
pack ppc64_exec 4.2.4 brute --brute
pack ppc64le_exec 5.3.1 fd0 --filter=0xd0
pack mips_exec 5.3.1 lzma --lzma
pack mipsel_exec 3.96 def
pack riscv64_exec 5.3.1 f55 --filter=0x55
pack w32_exe.exe 5.3.1 def
pack w32_exe.exe 5.3.1 exact --exact
pack w32_exe.exe 4.2.4 lzma --lzma
pack w32_exe.exe 5.3.1 f14 --filter=0x14
pack w32_exe.exe 5.3.1 f46 --filter=0x46
pack w32_exe.exe 5.3.1 icons1 --compress-icons=1
pack w32_dll.dll 5.3.1 def
pack w32_fwd.dll 5.3.1 def
pack w32_fixed.exe 4.2.4 def
pack w32_ovl.exe 5.3.1 def
pack w64_exe.exe 5.3.1 def
pack w64_exe.exe 5.3.1 exact --exact
pack w64_dll.dll 4.2.4 nrv2d --nrv2d -1
pack w64_dll.dll 5.3.1 icons2 --compress-icons=2
pack warm64_exe.exe 5.3.1 def
# UPX 3.96 PE output (its upx -d differs from later releases, see manifest.json "normalize")
pack w32_exe.exe 3.96 def
pack w64_exe.exe 3.96 lzma --lzma
pack w32_dll.dll 3.96 def
# single-opcode i386 filters (CALL only / JMP only)
pack w32_exe.exe 5.3.1 f11 --filter=0x11
pack w32_exe.exe 5.3.1 f12 --filter=0x12
pack w32_exe.exe 5.3.1 f25 --filter=0x25
pack w32_dll.dll 5.3.1 brute --brute
cut -f1-4 $LOG
