#!/usr/bin/env bash
set -euo pipefail

# Verify bit-exact .ivf output of HybridBin vs OriginalBin_LTO_on_PGO_off on Preset 5.
# Usage:
#   ./tools/hybrid_bench/verify_bitexact.sh [clip_key_or_path] [extra hybrid flags...]
# Example:
#   ./tools/hybrid_bench/verify_bitexact.sh CLIP_1080P --enable-cdef-hybrid 1

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"

BASE_DIR="${BASE_DIR:-$REPO_ROOT/OriginalBin_LTO_on_PGO_off}"
HYB_DIR="$REPO_ROOT/HybridBin"
TMP_DIR="$BENCH_DIR/tmp_verify"
mkdir -p "$TMP_DIR"

CLIP_ARG="${1:-CLIP_1080P}"
if [[ $# -gt 0 ]]; then shift; fi
HYB_FLAGS=("$@")

case "$CLIP_ARG" in
    CLIP_1080P) CLIP="$CLIP_1080P" ;;
    CLIP_720P)  CLIP="$CLIP_720P" ;;
    *)          CLIP="$CLIP_ARG" ;;
esac

PRESET="${PRESET:-$DEFAULT_PRESET}"
KEYINT="${KEYINT:-$DEFAULT_KEYINT}"
CRFS=(${CRFS:-24 32 36})

if [[ ! -f "$CLIP" ]]; then
    echo "[verify] ERROR: clip not found: $CLIP" >&2
    exit 1
fi

CLIP_NAME="$(basename "$CLIP")"
PASS=1

for CRF in "${CRFS[@]}"; do
    BASE_IVF="$TMP_DIR/base_p${PRESET}_crf${CRF}.ivf"
    HYB_IVF="$TMP_DIR/hyb_p${PRESET}_crf${CRF}.ivf"

    echo "[verify] Running BASE  ($CLIP_NAME, p=$PRESET, crf=$CRF, keyint=$KEYINT)..."
    LD_LIBRARY_PATH="$BASE_DIR" "$BASE_DIR/SvtAv1EncApp" \
        --preset "$PRESET" --crf "$CRF" --keyint "$KEYINT" --no-progress 1 \
        -i "$CLIP" -b "$BASE_IVF" >/dev/null

    echo "[verify] Running HYBRID ($CLIP_NAME, p=$PRESET, crf=$CRF, keyint=$KEYINT, flags='${HYB_FLAGS[*]:-none}')..."
    LD_LIBRARY_PATH="$HYB_DIR" "$HYB_DIR/SvtAv1EncApp" \
        --preset "$PRESET" --crf "$CRF" --keyint "$KEYINT" --no-progress 1 \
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

rm -rf "$TMP_DIR"
if [[ "$PASS" -ne 1 ]]; then
    exit 1
fi
