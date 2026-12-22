#!/usr/bin/env bash
set -euo pipefail

# Repeatable Preset 5 @ 1080p benchmark: OriginalBin_LTO_PGO_off vs HybridBin.
# Logs every run summary to tools/hybrid_bench/results.tsv.
# Usage:
#   ./tools/hybrid_bench/bench_p5_1080p.sh [clip_key_or_path] [extra hybrid flags...]
# Env overrides:
#   RUNS=3 WARMUP=1 CRF=32 KEYINT=30 PRESET=5 LABEL="h_v0.1"

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"

BASE_DIR="$REPO_ROOT/OriginalBin_LTO_PGO_off"
HYB_DIR="$REPO_ROOT/HybridBin"
RESULTS="$BENCH_DIR/results.tsv"
TMP_DIR="$BENCH_DIR/tmp_bench"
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
CRF="${CRF:-$DEFAULT_CRF}"
KEYINT="${KEYINT:-$DEFAULT_KEYINT}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
FRAMES="${FRAMES:-}"
FRAMES_ARG=()
if [[ -n "$FRAMES" ]]; then FRAMES_ARG=(--frames "$FRAMES"); fi
CLIP_NAME="$(basename "$CLIP")"
FLAG_STR="${HYB_FLAGS[*]:-none}"

if [[ ! -f "$CLIP" ]]; then
    echo "[bench] ERROR: clip not found: $CLIP" >&2
    exit 1
fi

if [[ ! -f "$RESULTS" ]]; then
    printf "date\tversion\tflags\tclip\tpreset\tcrf\tkeyint\tbase_fps\thyb_fps\tdelta_pct\tbase_sec\thyb_sec\tsha256_match\tivf_sha256\n" > "$RESULTS"
fi

HYB_VER="$(LD_LIBRARY_PATH="$HYB_DIR" "$HYB_DIR/SvtAv1EncApp" --version 2>&1 | grep -oE 'h_v[0-9]+\.[0-9]+' | head -n1 || echo 'unknown')"
LABEL="${LABEL:-$HYB_VER}"

run_series() {
    local name="$1"
    local bin_dir="$2"
    shift 2
    local out_ivf="$TMP_DIR/${name}.ivf"
    local extra=("$@")

    for ((i = 1; i <= WARMUP; i++)); do
        LD_LIBRARY_PATH="$bin_dir" "$bin_dir/SvtAv1EncApp" \
            --preset "$PRESET" --crf "$CRF" --keyint "$KEYINT" --no-progress 1 "${FRAMES_ARG[@]}" \
            -i "$CLIP" -b "$out_ivf" "${extra[@]}" >/dev/null 2>&1
    done

    local times=()
    local fpss=()
    for ((i = 1; i <= RUNS; i++)); do
        local log_file="$TMP_DIR/${name}_r${i}.log"
        local t0 t1 elapsed fps
        t0="$(date +%s%N)"
        LD_LIBRARY_PATH="$bin_dir" "$bin_dir/SvtAv1EncApp" \
            --preset "$PRESET" --crf "$CRF" --keyint "$KEYINT" --no-progress 1 "${FRAMES_ARG[@]}" \
            -i "$CLIP" -b "$out_ivf" "${extra[@]}" >"$log_file" 2>&1
        t1="$(date +%s%N)"
        elapsed="$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.4f", (b-a)/1e9 }')"
        fps="$(grep -oE '[0-9]+\.[0-9]+ fps' "$log_file" | tail -n1 | awk '{print $1}' || echo '0')"
        if [[ -z "$fps" ]]; then fps="0"; fi
        times+=("$elapsed")
        fpss+=("$fps")
        echo "  [$name run $i/$RUNS] wall=${elapsed}s enc_fps=${fps}" >&2
    done

    local hash
    hash="$(sha256sum "$out_ivf" | awk '{print $1}')"
    # Median of elapsed and fps
    local med_t med_fps
    med_t="$(printf '%s\n' "${times[@]}" | sort -n | sed -n "$(( (RUNS + 1) / 2 ))p")"
    med_fps="$(printf '%s\n' "${fpss[@]}" | sort -n | sed -n "$(( (RUNS + 1) / 2 ))p")"
    echo "${med_t}|${med_fps}|${hash}"
}

echo "[bench] Clip=$CLIP_NAME preset=$PRESET crf=$CRF keyint=$KEYINT warmup=$WARMUP runs=$RUNS version=$LABEL flags='$FLAG_STR'"
BASE_RES="$(run_series base "$BASE_DIR")"
HYB_RES="$(run_series hyb "$HYB_DIR" "${HYB_FLAGS[@]}")"

IFS='|' read -r BASE_SEC BASE_FPS BASE_HASH <<< "$BASE_RES"
IFS='|' read -r HYB_SEC HYB_FPS HYB_HASH <<< "$HYB_RES"

DELTA_PCT="$(awk -v b="$BASE_SEC" -v h="$HYB_SEC" 'BEGIN { printf "%+.2f", ((b/h) - 1.0) * 100.0 }')"
MATCH="NO"
if [[ "$BASE_HASH" == "$HYB_HASH" ]]; then MATCH="YES"; fi

NOW="$(date '+%Y-%m-%d %H:%M:%S')"
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$NOW" "$LABEL" "$FLAG_STR" "$CLIP_NAME" "$PRESET" "$CRF" "$KEYINT" \
    "$BASE_FPS" "$HYB_FPS" "$DELTA_PCT" "$BASE_SEC" "$HYB_SEC" "$MATCH" "$HYB_HASH" >> "$RESULTS"

echo "----------------------------------------------------------------"
echo "  Baseline : ${BASE_SEC}s (${BASE_FPS} fps)  sha256=${BASE_HASH:0:16}..."
echo "  Hybrid   : ${HYB_SEC}s (${HYB_FPS} fps)  sha256=${HYB_HASH:0:16}..."
echo "  Delta    : ${DELTA_PCT}% wall-time speedup  |  Bit-exact: ${MATCH}"
echo "  Logged   : $RESULTS"
echo "----------------------------------------------------------------"

rm -rf "$TMP_DIR"
if [[ "$MATCH" != "YES" ]]; then
    exit 1
fi
