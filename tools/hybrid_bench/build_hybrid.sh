#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$REPO_ROOT/Build/linux"
JOBS="${JOBS:-$(nproc)}"
PGO_CACHE_DIR="${PGO_CACHE_DIR:-$SCRIPT_DIR/.pgo_cache/objective-1-fast}"

# shellcheck source=/dev/null
source "$SCRIPT_DIR/power_env.sh"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/common.sh"

BUILD_MODE="release"
INC=0
DIST=0
ENABLE_LTO=1
ENABLE_PGO=1
PGO_VIDEOS_DIR=""
OUT_BIN_DIR=""

usage() {
    cat <<'EOF'
Build SVT-AV1 hybrid binary and copy Bin/<Release|Debug>/* into output dir.
Normal builds use SP=OFF, NATIVE=OFF, and $ORIGIN RUNPATH.
Temporarily sets fan level 7 and clears cpuguard override during build, then restores on EXIT.

Usage:
  ./tools/hybrid_bench/build_hybrid.sh [options]

Options:
  --release               Build Release (default)
  --debug                 Build Debug
  --inc                   Incremental rebuild using existing configured build tree
  --dist                  Build FFmpeg-compatible static + shared dist tarballs
                          (LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF, SKIP_INSTALL_RPATH=ON, CMAKE_INSTALL_LIBDIR=lib)
  --enable-lto            Enable LTO (default)
  --disable-lto           Disable LTO
  --enable-pgo            Enable PGO (default; fetches & caches objective-1-fast)
  --disable-pgo           Disable PGO
  --pgo-videos-dir <dir>  Use custom directory of .y4m clips for PGO instead of objective-1-fast
  --out-dir <dir>         Output directory (default: HybridBin, HybridBin_Debug, or dist for --dist)
  -h, --help              Show this help

Env overrides:
  JOBS=<n>                Parallel build jobs (default: nproc)
  PGO_CACHE_DIR=<dir>     Cache directory for objective-1-fast PGO clips

Examples:
  ./tools/hybrid_bench/build_hybrid.sh --inc --disable-pgo
  ./tools/hybrid_bench/build_hybrid.sh --disable-pgo
  ./tools/hybrid_bench/build_hybrid.sh --dist
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release)          BUILD_MODE="release"; shift ;;
        --debug)            BUILD_MODE="debug"; shift ;;
        --inc)              INC=1; shift ;;
        --dist)             DIST=1; shift ;;
        --enable-lto)       ENABLE_LTO=1; shift ;;
        --disable-lto)      ENABLE_LTO=0; shift ;;
        --enable-pgo)       ENABLE_PGO=1; shift ;;
        --disable-pgo)      ENABLE_PGO=0; shift ;;
        --pgo-videos-dir)
            [[ $# -ge 2 ]] || { echo "[build_hybrid] ERROR: --pgo-videos-dir requires a path" >&2; exit 1; }
            PGO_VIDEOS_DIR="$2"; shift 2 ;;
        --pgo-videos-dir=*) PGO_VIDEOS_DIR="${1#*=}"; shift ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "[build_hybrid] ERROR: --out-dir requires a path" >&2; exit 1; }
            OUT_BIN_DIR="$2"; shift 2 ;;
        --out-dir=*)        OUT_BIN_DIR="${1#*=}"; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)
            echo "[build_hybrid] ERROR: unknown option: $1" >&2
            usage >&2
            exit 1 ;;
    esac
done

if [[ "$BUILD_MODE" == "debug" ]]; then
    BUILD_SUBDIR="Debug"
    DEFAULT_OUT="$REPO_ROOT/HybridBin_Debug"
else
    BUILD_SUBDIR="Release"
    DEFAULT_OUT="$REPO_ROOT/HybridBin"
fi
if [[ "$DIST" -eq 1 ]]; then
    DEFAULT_OUT="$REPO_ROOT/dist"
fi
TARGET_BUILD_DIR="$BUILD_DIR/$BUILD_SUBDIR"
BIN_SRC_DIR="$REPO_ROOT/Bin/$BUILD_SUBDIR"
OUT_BIN_DIR="${OUT_BIN_DIR:-$DEFAULT_OUT}"

if [[ -n "$PGO_VIDEOS_DIR" && ! -d "$PGO_VIDEOS_DIR" ]]; then
    echo "[build_hybrid] ERROR: --pgo-videos-dir not found: $PGO_VIDEOS_DIR" >&2
    exit 1
fi

power_env_save
BUILD_START_TS="$(date +%s)"
on_exit() {
    power_env_restore 5
    echo "[build_hybrid] Time Taken: $(fmt_elapsed "$(( $(date +%s) - BUILD_START_TS ))")"
}
trap on_exit EXIT
echo "[build_hybrid] Setting fan level 7 and clearing cpuguard override for build..."
fan_yoga_gen6 level 7 >/dev/null
cpuguard clear-override-conf-flag >/dev/null

# Resolve PGO clip source once (custom dir > local cache > official download + cache save)
PGO_NEEDS_CACHE_SAVE=0
RESOLVED_PGO_VIDEOS=""
if [[ -n "$PGO_VIDEOS_DIR" ]]; then
    RESOLVED_PGO_VIDEOS="$PGO_VIDEOS_DIR"
elif [[ -d "$PGO_CACHE_DIR" ]] && compgen -G "$PGO_CACHE_DIR/*.y4m" >/dev/null; then
    RESOLVED_PGO_VIDEOS="$PGO_CACHE_DIR"
else
    PGO_NEEDS_CACHE_SAVE=1
fi

if [[ "$DIST" -eq 1 ]]; then
    # Fail fast if packaging/LTO static-link preconditions are broken.
    "$SCRIPT_DIR/verify_dist.sh" --pre

    # FFmpeg-compatible dist mode: build static + shared (LTO=ON, PGO=ON, SP=OFF, no install RPATH)
    DIST_WORK="$BUILD_DIR/dist_work"
    rm -rf "$DIST_WORK" "$OUT_BIN_DIR"
    mkdir -p "$DIST_WORK" "$OUT_BIN_DIR"

    GEN_ARG=()
    if command -v ninja >/dev/null 2>&1; then
        GEN_ARG=(-G Ninja)
    fi

    build_dist_variant() {
        local kind="$1"       # static | shared
        local shared_flag="$2" # OFF | ON
        local bdir="$DIST_WORK/build-$kind"
        local prefix="$DIST_WORK/install-$kind"
        local pgo_cmake=(-DSVT_AV1_PGO=ON)
        if [[ -n "$RESOLVED_PGO_VIDEOS" ]]; then
            pgo_cmake+=(-DSVT_AV1_PGO_CUSTOM_VIDEOS="$RESOLVED_PGO_VIDEOS")
        fi

        echo "[build_hybrid] --dist building $kind ($BUILD_SUBDIR, LTO=ON, PGO=ON, SP=OFF, SKIP_INSTALL_RPATH=ON, -j$JOBS)..."
        cmake -S "$REPO_ROOT" -B "$bdir" "${GEN_ARG[@]}" \
            -DCMAKE_C_COMPILER=gcc \
            -DCMAKE_CXX_COMPILER=g++ \
            -DCMAKE_BUILD_TYPE="$BUILD_SUBDIR" \
            -DBUILD_SHARED_LIBS="$shared_flag" \
            -DBUILD_APPS=ON \
            -DBUILD_TESTING=OFF \
            -DSVT_AV1_LTO=ON \
            "${pgo_cmake[@]}" \
            -DENABLE_STACK_PROTECTOR=OFF \
            -DNATIVE=OFF \
            -DCMAKE_SKIP_INSTALL_RPATH=ON \
            -DCMAKE_INSTALL_LIBDIR=lib \
            -DCMAKE_INSTALL_PREFIX="$prefix"

        LD_LIBRARY_PATH="$BIN_SRC_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            cmake --build "$bdir" --target RunPGO --parallel "$JOBS"

        local gcda_count
        gcda_count="$(find "$bdir" -name '*.gcda' | wc -l)"
        echo "[build_hybrid] --dist $kind PGO profile files (.gcda): $gcda_count"
        if [[ "$gcda_count" -eq 0 ]]; then
            echo "[build_hybrid] ERROR: no .gcda files generated for --dist $kind; aborting!" >&2
            exit 1
        fi

        if [[ "$PGO_NEEDS_CACHE_SAVE" -eq 1 && -d "$bdir/objective-1-fast" ]]; then
            mkdir -p "$PGO_CACHE_DIR"
            cp -a "$bdir/objective-1-fast/." "$PGO_CACHE_DIR/"
            RESOLVED_PGO_VIDEOS="$PGO_CACHE_DIR"
            PGO_NEEDS_CACHE_SAVE=0
            echo "[build_hybrid] Cached objective-1-fast clips to $PGO_CACHE_DIR"
        fi

        cmake --install "$bdir"
        tar -czf "$OUT_BIN_DIR/svt-av1-hybrid-${kind}.tar.gz" -C "$prefix" .
        echo "[build_hybrid] Wrote $OUT_BIN_DIR/svt-av1-hybrid-${kind}.tar.gz"
    }

    build_dist_variant static OFF
    build_dist_variant shared ON
    "$SCRIPT_DIR/verify_dist.sh" --post --dist-dir "$OUT_BIN_DIR"
    echo "[build_hybrid] --dist complete:"
    ls -lh "$OUT_BIN_DIR"/svt-av1-hybrid-*.tar.gz
    VER_TAG="$(grep -oE 'h_v[0-9]+\.[0-9]+' "$REPO_ROOT/Source/API/EbSvtAv1Enc.h" | head -n1 || echo 'h_vX.Y')"
    cat <<EOF

[build_hybrid] Next steps to publish GitHub Release (.github/workflows/release.yml):
  1. Commit your changes + dist/*.tar.gz, then push main and create the tag:
       git push origin main
       git tag ${VER_TAG}
       git push origin ${VER_TAG}
  2. To move & re-publish an existing tag (triggers release workflow again):
       git tag -f ${VER_TAG}
       git push -f origin ${VER_TAG}
  (Note: pushing  main  or  amended main  alone does NOT trigger release.yml; only pushing an h_v* tag does.)

EOF
    exit 0
fi

LTO_FLAG="--disable-lto"
[[ "$ENABLE_LTO" -eq 1 ]] && LTO_FLAG="--enable-lto"

PGO_FLAGS=("--disable-pgo")
if [[ "$ENABLE_PGO" -eq 1 ]]; then
    PGO_FLAGS=("--enable-pgo")
    if [[ -n "$RESOLVED_PGO_VIDEOS" ]]; then
        [[ "$RESOLVED_PGO_VIDEOS" == "$PGO_CACHE_DIR" ]] && echo "[build_hybrid] Using cached objective-1-fast clips from $PGO_CACHE_DIR"
        PGO_FLAGS+=("--pgo-videos=$RESOLVED_PGO_VIDEOS")
    fi
fi

if [[ "$INC" -eq 1 ]]; then
    if [[ ! -f "$TARGET_BUILD_DIR/build.ninja" && ! -f "$TARGET_BUILD_DIR/Makefile" ]]; then
        echo "[build_hybrid] ERROR: --inc requested, but $TARGET_BUILD_DIR is not configured yet. Run without --inc first." >&2
        exit 1
    fi
    echo "[build_hybrid] Incremental $BUILD_SUBDIR build (-j$JOBS)..."
    cmake --build "$TARGET_BUILD_DIR" --parallel "$JOBS"
else
    echo "[build_hybrid] $BUILD_SUBDIR configure + build ($LTO_FLAG ${PGO_FLAGS[*]}, -j$JOBS)..."
    (
        cd "$BUILD_DIR"
        CC=gcc CXX=g++ ./build.sh "$BUILD_MODE" "$LTO_FLAG" "${PGO_FLAGS[@]}" --disable-native --jobs="$JOBS" -- \
            -DENABLE_STACK_PROTECTOR=OFF \
            -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
            -DCMAKE_INSTALL_RPATH='$ORIGIN'
    )
    if [[ "$ENABLE_PGO" -eq 1 && "$PGO_NEEDS_CACHE_SAVE" -eq 1 && -d "$TARGET_BUILD_DIR/objective-1-fast" ]]; then
        mkdir -p "$PGO_CACHE_DIR"
        cp -a "$TARGET_BUILD_DIR/objective-1-fast/." "$PGO_CACHE_DIR/"
        echo "[build_hybrid] Cached objective-1-fast clips to $PGO_CACHE_DIR"
    fi
fi

rm -rf "$OUT_BIN_DIR"
mkdir -p "$OUT_BIN_DIR"
cp -a "$BIN_SRC_DIR/." "$OUT_BIN_DIR/"
rm -f "$OUT_BIN_DIR/libSvtAv1Enc.a"

echo "[build_hybrid] Installed to $OUT_BIN_DIR:"
"$OUT_BIN_DIR/SvtAv1EncApp" --version
