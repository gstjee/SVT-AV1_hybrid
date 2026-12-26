#!/usr/bin/env bash
set -euo pipefail

# Build SVT-AV1 hybrid Release binary with LTO=OFF and PGO=OFF (matching baseline)
# and copy Bin/Release/* into HybridBin/.
# Usage:
#   ./tools/hybrid_bench/build_hybrid.sh           # clean configure + build
#   ./tools/hybrid_bench/build_hybrid.sh --inc     # fast incremental rebuild

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/Build/linux"
RELEASE_DIR="$BUILD_DIR/Release"
OUT_BIN_DIR="$REPO_ROOT/HybridBin"
JOBS="${JOBS:-$(nproc)}"

INC=0
if [[ "${1:-}" == "--inc" ]]; then
    INC=1
fi

if [[ "$INC" -eq 1 && -f "$RELEASE_DIR/build.ninja" || "$INC" -eq 1 && -f "$RELEASE_DIR/Makefile" ]]; then
    echo "[build_hybrid] Incremental build (-j$JOBS)..."
    cmake --build "$RELEASE_DIR" --parallel "$JOBS"
else
    echo "[build_hybrid] Release configure + build (LTO=OFF, PGO=OFF, -j$JOBS)..."
    (
        cd "$BUILD_DIR"
        CC=gcc CXX=g++ ./build.sh release --disable-lto --disable-pgo --jobs="$JOBS" -- -DENABLE_STACK_PROTECTOR=OFF
    )
fi

rm -rf "$OUT_BIN_DIR"
mkdir -p "$OUT_BIN_DIR"
cp -a "$REPO_ROOT/Bin/Release/." "$OUT_BIN_DIR/"

echo "[build_hybrid] Installed to $OUT_BIN_DIR:"
LD_LIBRARY_PATH="$OUT_BIN_DIR" "$OUT_BIN_DIR/SvtAv1EncApp" --version
