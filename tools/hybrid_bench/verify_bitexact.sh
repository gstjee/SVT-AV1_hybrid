#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Verify bit-exact .ivf output of HybridBin vs OriginalBin/ffmpeg_builds on Preset 5.

Usage:
  ./tools/hybrid_bench/verify_bitexact.sh [clip_key_or_path] [extra hybrid flags...]
  ./tools/hybrid_bench/verify_bitexact.sh -h | --help

Clip keys (defined in clips.conf):
  CLIP_H10S (default), CLIP_TESTSRC2, or absolute path

Env overrides:
  BASE_DIR=...     Baseline dir or executable path (default: OriginalBin/ffmpeg_builds)
  BASE_BIN=...     Baseline executable binary path
  BASE_TAR=...     Baseline static or shared .tar.gz
  HYB_DIR=...      Hybrid dir or executable path (default: HybridBin)
  HYB_BIN=...      Hybrid executable binary path
  HYB_TAR=...      Hybrid static or shared .tar.gz
  PRESET=5         Encoder preset (default from clips.conf)
  KEYINT=""        Keyint override (empty = encoder default)
  CRFS="24 32 36"  Space-separated list of CRF values to verify

Example:
  CRFS="10 24 32 34 36" ./tools/hybrid_bench/verify_bitexact.sh CLIP_H10S --enable-avx512-tx-opt 1
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"
# shellcheck source=/dev/null
source "$BENCH_DIR/common.sh"

BASE_DIR="${BASE_DIR:-$REPO_ROOT/OriginalBin/ffmpeg_builds}"
BASE_BIN="${BASE_BIN:-}"
BASE_TAR="${BASE_TAR:-}"
HYB_DIR="${HYB_DIR:-$REPO_ROOT/HybridBin}"
HYB_BIN="${HYB_BIN:-}"
HYB_TAR="${HYB_TAR:-}"
TMP_DIR="$BENCH_DIR/tmp_verify"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

BASE_EXE=""
HYB_EXE=""
resolve_side verify base "$BASE_DIR" "$BASE_BIN" "$BASE_TAR" "$TMP_DIR" BASE_DIR BASE_EXE
resolve_side verify hyb  "$HYB_DIR"  "$HYB_BIN"  "$HYB_TAR"  "$TMP_DIR" HYB_DIR  HYB_EXE

CLIP_ARG="${1:-CLIP_H10S}"
if [[ $# -gt 0 ]]; then shift; fi
HYB_FLAGS=("$@")

CLIP=""
resolve_clip verify "$CLIP_ARG" CLIP

PRESET="${PRESET:-$DEFAULT_PRESET}"
KEYINT="${KEYINT-$DEFAULT_KEYINT}"
read -r -a CRFS <<< "${CRFS:-24 32 36}"

KEYINT_ARG=()
if [[ -n "$KEYINT" ]]; then KEYINT_ARG=(--keyint "$KEYINT"); fi

CLIP_NAME="$(basename "$CLIP")"
PASS=1

for CRF in "${CRFS[@]}"; do
    BASE_IVF="$TMP_DIR/base_p${PRESET}_crf${CRF}.ivf"
    HYB_IVF="$TMP_DIR/hyb_p${PRESET}_crf${CRF}.ivf"

    echo "[verify] Running BASE  ($CLIP_NAME, p=$PRESET, crf=$CRF, keyint=${KEYINT:-default})..."
    LD_LIBRARY_PATH="$BASE_DIR" "$BASE_EXE" \
        --preset "$PRESET" --crf "$CRF" "${KEYINT_ARG[@]}" --no-progress 1 \
        -i "$CLIP" -b "$BASE_IVF" >/dev/null

    echo "[verify] Running HYBRID ($CLIP_NAME, p=$PRESET, crf=$CRF, keyint=${KEYINT:-default}, flags='${HYB_FLAGS[*]:-none}')..."
    LD_LIBRARY_PATH="$HYB_DIR" "$HYB_EXE" \
        --preset "$PRESET" --crf "$CRF" "${KEYINT_ARG[@]}" --no-progress 1 \
        -i "$CLIP" -b "$HYB_IVF" "${HYB_FLAGS[@]}" >/dev/null

    BASE_HASH="$(sha256sum "$BASE_IVF" | awk '{print $1}')"
    HYB_HASH="$(sha256sum "$HYB_IVF" | awk '{print $1}')"
    BASE_SZ="$(stat -c%s "$BASE_IVF")"
    HYB_SZ="$(stat -c%s "$HYB_IVF")"

    if [[ "$BASE_HASH" == "$HYB_HASH" ]]; then
        echo "[verify] PASS crf=$CRF size=$BASE_SZ sha256=$BASE_HASH"
    else
        echo "[verify] FAIL crf=$CRF base_sz=$BASE_SZ hyb_sz=$HYB_SZ"
        echo "         base=$BASE_HASH"
        echo "         hyb =$HYB_HASH"
        PASS=0
    fi
done

if [[ "$PASS" -ne 1 ]]; then
    exit 1
fi
