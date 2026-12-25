#!/usr/bin/env bash
set -euo pipefail

# Profile SVT-AV1 using LD_PRELOAD prof_sigprof.so and symbolize the output.
# Automatically compiles prof_sigprof.so if missing or older than prof_sigprof.c.
#
# Usage:
#   ./tools/hybrid_bench/prof/profile_p5_1080p.sh [clip_key_or_path] [extra encoder flags...]
# Env overrides:
#   BIN_DIR="$REPO_ROOT/HybridBin" PRESET=5 CRF=34 KEYINT="" FRAMES=""
#   LABEL="prof" PROF_OUT=".../prof_${LABEL}.txt" SYM_OUT=".../sym_${LABEL}.txt" TOP_N=60

PROF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$PROF_DIR/.." && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"

PROF_SRC="$PROF_DIR/prof_sigprof.c"
PROF_SO="$PROF_DIR/prof_sigprof.so"
BIN_DIR="${BIN_DIR:-$REPO_ROOT/HybridBin}"
PRESET="${PRESET:-$DEFAULT_PRESET}"
CRF="${CRF:-$DEFAULT_CRF}"
KEYINT="${KEYINT-$DEFAULT_KEYINT}"
FRAMES="${FRAMES:-}"
TOP_N="${TOP_N:-60}"

CLIP_ARG="${1:-CLIP_H10S}"
if [[ $# -gt 0 ]]; then shift; fi
ENC_FLAGS=("$@")

case "$CLIP_ARG" in
    CLIP_H10S)     CLIP="$CLIP_H10S" ;;
    CLIP_TESTSRC2) CLIP="$CLIP_TESTSRC2" ;;
    CLIP_1080P)    CLIP="$CLIP_1080P" ;;
    CLIP_720P)     CLIP="$CLIP_720P" ;;
    *)             CLIP="$CLIP_ARG" ;;
esac

if [[ ! -f "$CLIP" ]]; then
    echo "[profile] ERROR: clip not found: $CLIP" >&2
    exit 1
fi

if [[ ! -f "$PROF_SO" || "$PROF_SRC" -nt "$PROF_SO" ]]; then
    echo "[profile] Building $PROF_SO..."
    gcc -O2 -shared -fPIC "$PROF_SRC" -o "$PROF_SO" -ldl -lpthread -lrt
fi

LABEL="${LABEL:-$(LD_LIBRARY_PATH="$BIN_DIR" "$BIN_DIR/SvtAv1EncApp" --version 2>&1 | grep -oE 'h_v[0-9]+\.[0-9]+' | head -n1 || echo 'run')}"
PROF_OUT="${PROF_OUT:-$PROF_DIR/prof_${LABEL}.txt}"
SYM_OUT="${SYM_OUT:-$PROF_DIR/sym_${LABEL}.txt}"

ARGS=(--preset "$PRESET" --crf "$CRF" --no-progress 1)
if [[ -n "$KEYINT" ]]; then ARGS+=(--keyint "$KEYINT"); fi
if [[ -n "$FRAMES" ]]; then ARGS+=(--frames "$FRAMES"); fi
ARGS+=("${ENC_FLAGS[@]}" -i "$CLIP" -b /dev/null)

START_TS="$(date +%s)"
echo "[profile] Clip=$(basename "$CLIP") preset=$PRESET crf=$CRF bin=$BIN_DIR flags='${ENC_FLAGS[*]:-none}'"
PROF_OUT="$PROF_OUT" LD_PRELOAD="$PROF_SO" LD_LIBRARY_PATH="$BIN_DIR" \
    "$BIN_DIR/SvtAv1EncApp" "${ARGS[@]}" >/dev/null 2>&1

python3 "$PROF_DIR/symbolize.py" "$PROF_OUT" "$BIN_DIR/SvtAv1EncApp" "$TOP_N" > "$SYM_OUT"
ELAPSED=$(( $(date +%s) - START_TS ))
if (( ELAPSED >= 60 )); then
    TIME_STR="$((ELAPSED / 60))m $((ELAPSED % 60))s (${ELAPSED}s)"
else
    TIME_STR="${ELAPSED}s"
fi

head -n 28 "$SYM_OUT"
echo "----------------------------------------------------------------"
echo "  Raw Profile    : $PROF_OUT"
echo "  Symbolized     : $SYM_OUT"
echo "  Time Taken     : $TIME_STR"
echo "----------------------------------------------------------------"
