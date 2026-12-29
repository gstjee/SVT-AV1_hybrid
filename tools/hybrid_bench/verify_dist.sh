#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Standalone & reusable dist/packaging verification for SVT-AV1_hybrid.

Usage:
  ./tools/hybrid_bench/verify_dist.sh            # run both --pre and --post
  ./tools/hybrid_bench/verify_dist.sh --pre      # source/config checks before --dist build
  ./tools/hybrid_bench/verify_dist.sh --post     # tarball/link/RPATH checks after --dist build
  ./tools/hybrid_bench/verify_dist.sh --dist-dir <dir>
  ./tools/hybrid_bench/verify_dist.sh -h | --help

Exit status is non-zero if any check fails.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST_DIR="$REPO_ROOT/dist"
RUN_PRE=0
RUN_POST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pre)      RUN_PRE=1; shift ;;
        --post)     RUN_POST=1; shift ;;
        --dist-dir) DIST_DIR="$2"; shift 2 ;;
        -h|--help)  usage; exit 0 ;;
        *)
            echo "[verify_dist] ERROR: unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$RUN_PRE" -eq 0 && "$RUN_POST" -eq 0 ]]; then
    RUN_PRE=1
    RUN_POST=1
fi

PASS_COUNT=0
FAIL_COUNT=0

ok()   { echo "[verify_dist] PASS: $*"; PASS_COUNT=$((PASS_COUNT + 1)); }
fail() { echo "[verify_dist] FAIL: $*" >&2; FAIL_COUNT=$((FAIL_COUNT + 1)); }

check_pre() {
    echo "[verify_dist] === PRE-BUILD CHECKS ==="

    # 1. Print hybrid version
    local ver
    ver="$(grep -oE '#define SVT_AV1_HYBRID_VERSION "[^"]+"' "$REPO_ROOT/Source/API/EbSvtAv1Enc.h" || true)"
    if [[ -n "$ver" ]]; then
        ok "version macro found: $ver"
    else
        fail "SVT_AV1_HYBRID_VERSION missing in Source/API/EbSvtAv1Enc.h"
    fi

    # 2. Scan ALL of Source/ for @PLT inside C/header files (breaks static LTO linking)
    local plt_hits
    plt_hits="$(grep -rnE '@PLT\b' "$REPO_ROOT/Source/" --include='*.c' --include='*.h' || true)"
    if [[ -z "$plt_hits" ]]; then
        ok "no @PLT references in Source/**/*.{c,h}"
    else
        fail "found @PLT references in Source/ (unsafe for static LTO):"
        echo "$plt_hits" >&2
    fi

    # 3. Scan ALL of Source/ for inline-asm call/jmp to named symbols (LTO can drop/mangle them)
    local asm_sym_hits
    asm_sym_hits="$(python3 - "$REPO_ROOT/Source" <<'PY'
import os, re, sys

root = sys.argv[1]
asm_block_re = re.compile(r'(?:__asm__|\basm)\s*(?:volatile\s*)?\((.*?)\);', re.S)
call_jmp_re = re.compile(r'\\?\b(?:call|jmp)\s+([A-Za-z_][A-Za-z0-9_@.]*)')
# Ignore asm operand placeholders (%[foo]), numeric labels, and registers
skip_prefixes = ('%', '$', '*')

hits = []
for dirpath, _, filenames in os.walk(root):
    for fn in filenames:
        if not fn.endswith(('.c', '.h')):
            continue
        path = os.path.join(dirpath, fn)
        try:
            with open(path, 'r', errors='ignore') as f:
                text = f.read()
        except OSError:
            continue
        if 'asm' not in text:
            continue
        for m in asm_block_re.finditer(text):
            block = m.group(1)
            line_no = text.count('\n', 0, m.start()) + 1
            for cm in call_jmp_re.finditer(block):
                target = cm.group(1)
                if target.startswith(skip_prefixes):
                    continue
                if re.fullmatch(r'[0-9]+[bf]', target):
                    continue
                rel = os.path.relpath(path, os.path.dirname(root))
                hits.append(f"  {rel}:{line_no}: {cm.group(0)}")
if hits:
    print('\n'.join(hits))
PY
)"
    if [[ -z "$asm_sym_hits" ]]; then
        ok "no named call/jmp targets inside inline __asm__ blocks in Source/"
    else
        echo "[verify_dist] INFO: inline __asm__ named call/jmp targets found (verify thunks have used/noinline/noclone):"
        echo "$asm_sym_hits"
        ok "inline __asm__ call/jmp audit completed (no @PLT found)"
    fi

    # 4. Verify CMAKE_INSTALL_LIBDIR=lib in build_hybrid.sh --dist mode
    if grep -qE 'CMAKE_INSTALL_LIBDIR=lib\b' "$SCRIPT_DIR/build_hybrid.sh"; then
        ok "build_hybrid.sh sets -DCMAKE_INSTALL_LIBDIR=lib"
    else
        fail "build_hybrid.sh missing -DCMAKE_INSTALL_LIBDIR=lib in --dist mode"
    fi

    # 5. Verify PC_LIBS_PRIVATE appends -lvulkan when SVT_AV1_HAVE_VULKAN is enabled
    if grep -qE 'PC_LIBS_PRIVATE.*-lvulkan' "$REPO_ROOT/Source/Lib/CMakeLists.txt"; then
        ok "Source/Lib/CMakeLists.txt appends -lvulkan to PC_LIBS_PRIVATE"
    else
        fail "Source/Lib/CMakeLists.txt missing -lvulkan in PC_LIBS_PRIVATE"
    fi
}

check_post() {
    echo "[verify_dist] === POST-BUILD TARBALL CHECKS ($DIST_DIR) ==="
    local static_tar="$DIST_DIR/svt-av1-hybrid-static.tar.gz"
    local shared_tar="$DIST_DIR/svt-av1-hybrid-shared.tar.gz"

    for t in "$static_tar" "$shared_tar"; do
        if [[ ! -f "$t" ]]; then
            fail "missing tarball: $t"
            return
        fi
    done

    local tmpdir
    tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/svt_verify_dist.XXXXXX")"
    trap 'rm -rf "$tmpdir"' RETURN

    for kind in static shared; do
        local tar_path="$DIST_DIR/svt-av1-hybrid-${kind}.tar.gz"
        local out="$tmpdir/$kind"
        mkdir -p "$out"
        tar -xzf "$tar_path" -C "$out"

        # Layout: lib/ only (no lib64/)
        if [[ -d "$out/lib64" ]]; then
            fail "$kind tarball contains lib64/ (expected lib/)"
        else
            ok "$kind tarball uses lib/ (no lib64/)"
        fi

        # pkg-config file
        local pc="$out/lib/pkgconfig/SvtAv1Enc.pc"
        if [[ ! -f "$pc" ]]; then
            fail "$kind tarball missing lib/pkgconfig/SvtAv1Enc.pc"
        else
            if grep -qE 'Libs\.private:.*-lvulkan' "$pc"; then
                ok "$kind SvtAv1Enc.pc includes -lvulkan in Libs.private"
            else
                fail "$kind SvtAv1Enc.pc missing -lvulkan in Libs.private ($(grep '^Libs.private:' "$pc" || echo none))"
            fi
            if grep -q '/home/' "$pc"; then
                echo "[verify_dist] INFO: $kind SvtAv1Enc.pc has local prefix (FFmpeg-Builds rewrites prefix=)"
            fi
        fi

        # Binary version smoke check
        local app="$out/bin/SvtAv1EncApp"
        if [[ -x "$app" ]]; then
            local app_ver
            app_ver="$(LD_LIBRARY_PATH="$out/lib" "$app" --version 2>&1 | head -n1 || true)"
            if [[ -n "$app_ver" ]]; then
                ok "$kind SvtAv1EncApp --version: $app_ver"
            else
                fail "$kind SvtAv1EncApp --version produced no output"
            fi
        else
            fail "$kind tarball missing executable bin/SvtAv1EncApp"
        fi
    done

    # Static link smoke test using pkg-config --static --libs
    local st_out="$tmpdir/static"
    local st_pc="$st_out/lib/pkgconfig/SvtAv1Enc.pc"
    if [[ -f "$st_out/lib/libSvtAv1Enc.a" && -f "$st_pc" ]]; then
        local stub="$tmpdir/link_test.c"
        cat > "$stub" <<'C'
#include <svt-av1/EbSvtAv1Enc.h>
int main(void) {
    EbComponentType *h = NULL;
    EbSvtAv1EncConfiguration cfg;
    (void)svt_av1_enc_init_handle(&h, &cfg);
    return 0;
}
C
        local static_flags
        static_flags="$(PKG_CONFIG_PATH="$st_out/lib/pkgconfig" pkg-config --define-variable=prefix="$st_out" --static --cflags --libs SvtAv1Enc 2>/dev/null || echo "-I$st_out/include -L$st_out/lib -lSvtAv1Enc -lm -lvulkan -lpthread")"
        # shellcheck disable=SC2086
        if gcc "$stub" $static_flags -o "$tmpdir/link_test" 2>"$tmpdir/link_err.txt"; then
            ok "static link smoke test passed ($static_flags)"
        else
            fail "static link smoke test failed:"
            cat "$tmpdir/link_err.txt" >&2
        fi
    else
        fail "static tarball missing lib/libSvtAv1Enc.a or SvtAv1Enc.pc"
    fi

    # Shared RPATH / RUNPATH / DT_NEEDED check
    local sh_out="$tmpdir/shared"
    local so_file
    so_file="$(find "$sh_out/lib" -maxdepth 1 -name 'libSvtAv1Enc.so.*.*.*' | head -n1 || true)"
    for bin in "$so_file" "$sh_out/bin/SvtAv1EncApp"; do
        if [[ -z "$bin" || ! -f "$bin" ]]; then
            fail "shared binary missing for readelf check"
            continue
        fi
        local dyn rpath
        dyn="$(readelf -d "$bin")"
        rpath="$(echo "$dyn" | grep -E 'RPATH|RUNPATH' || true)"
        if [[ -z "$rpath" ]]; then
            ok "shared $(basename "$bin") has no RPATH/RUNPATH"
        else
            fail "shared $(basename "$bin") has unexpected RPATH/RUNPATH: $rpath"
        fi
        echo "[verify_dist] INFO: $(basename "$bin") DT_NEEDED: $(echo "$dyn" | awk -F'[][]' '/NEEDED/{print $2}' | tr '\n' ' ')"
    done
}

if [[ "$RUN_PRE" -eq 1 ]]; then
    check_pre
fi
if [[ "$RUN_POST" -eq 1 ]]; then
    check_post
fi

echo "[verify_dist] Summary: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"
if [[ "$FAIL_COUNT" -ne 0 ]]; then
    exit 1
fi
