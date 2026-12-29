#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Profile SVT-AV1 using LD_PRELOAD prof_sigprof.so and symbolize the output.
Automatically compiles prof_sigprof.so if missing or older than prof_sigprof.c.
Locks fan level 3 and 15W TDP (via power_env.sh) and runs a warmup pass by default
so sample counts stay repeatable across runs.

Usage:
  ./tools/hybrid_bench/prof/profile_p5_1080p.sh [clip_key_or_path] [extra encoder flags...]
  ./tools/hybrid_bench/prof/profile_p5_1080p.sh -h | --help

Clip keys (defined in clips.conf):
  CLIP_H10S (default), CLIP_TESTSRC2, or absolute path

Env overrides:
  BIN_DIR=...    Binary dir containing SvtAv1EncApp (default: HybridBin)
  PRESET=5       Encoder preset (default from clips.conf)
  CRF=34         CRF value (default from clips.conf)
  KEYINT=""      Keyint override (empty = encoder default)
  FRAMES=""      Limit encoded frames
  LOCK_POWER=1   Lock fan level 3 and 15W TDP via power_env.sh (restored on EXIT)
  WARMUP=1       Unprofiled warmup passes before sampling
  LABEL=<ver>    Output filename tag (default: hybrid version string)
  PROF_OUT=...   Raw profile output path (default: prof/prof_<LABEL>.txt)
  SYM_OUT=...    Symbolized output path (default: prof/sym_<LABEL>.txt)
  TOP_N=60       Number of top symbols to print/save
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

PROF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$PROF_DIR/.." && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"
# shellcheck source=/dev/null
source "$BENCH_DIR/power_env.sh"
# shellcheck source=/dev/null
source "$BENCH_DIR/common.sh"

PROF_SRC="$PROF_DIR/prof_sigprof.c"
PROF_SO="$PROF_DIR/prof_sigprof.so"
BIN_DIR="${BIN_DIR:-$REPO_ROOT/HybridBin}"
PRESET="${PRESET:-$DEFAULT_PRESET}"
CRF="${CRF:-$DEFAULT_CRF}"
KEYINT="${KEYINT-$DEFAULT_KEYINT}"
FRAMES="${FRAMES:-}"
LOCK_POWER="${LOCK_POWER:-1}"
WARMUP="${WARMUP:-1}"
TOP_N="${TOP_N:-60}"

CLIP_ARG="${1:-CLIP_H10S}"
if [[ $# -gt 0 ]]; then shift; fi
ENC_FLAGS=("$@")

CLIP=""
resolve_clip profile "$CLIP_ARG" CLIP

if [[ ! -f "$PROF_SO" || "$PROF_SRC" -nt "$PROF_SO" ]]; then
    echo "[profile] Building $PROF_SO..."
    gcc -O2 -shared -fPIC "$PROF_SRC" -o "$PROF_SO" -ldl -lpthread -lrt
fi

LABEL="${LABEL:-$(hybrid_ver_of "$BIN_DIR" "$BIN_DIR/SvtAv1EncApp")}"
PROF_OUT="${PROF_OUT:-$PROF_DIR/prof_${LABEL}.txt}"
SYM_OUT="${SYM_OUT:-$PROF_DIR/sym_${LABEL}.txt}"

ARGS=(--preset "$PRESET" --crf "$CRF" --no-progress 1)
if [[ -n "$KEYINT" ]]; then ARGS+=(--keyint "$KEYINT"); fi
if [[ -n "$FRAMES" ]]; then ARGS+=(--frames "$FRAMES"); fi
ARGS+=("${ENC_FLAGS[@]}" -i "$CLIP" -b /dev/null)

if [[ "$LOCK_POWER" -eq 1 ]]; then
    trap 'power_env_restore 0' EXIT
    power_env_lock_15w profile
fi

START_TS="$(date +%s)"
echo "[profile] Clip=$(basename "$CLIP") preset=$PRESET crf=$CRF lock_power=$LOCK_POWER warmup=$WARMUP bin=$BIN_DIR flags='${ENC_FLAGS[*]:-none}'"
for ((w = 1; w <= WARMUP; w++)); do
    echo "[profile] Warmup $w/$WARMUP..."
    LD_LIBRARY_PATH="$BIN_DIR" "$BIN_DIR/SvtAv1EncApp" "${ARGS[@]}" >/dev/null 2>&1
done
PROF_OUT="$PROF_OUT" LD_PRELOAD="$PROF_SO" LD_LIBRARY_PATH="$BIN_DIR" \
    "$BIN_DIR/SvtAv1EncApp" "${ARGS[@]}" >/dev/null 2>&1

python3 "$PROF_DIR/symbolize.py" "$PROF_OUT" "$BIN_DIR/SvtAv1EncApp" "$TOP_N" > "$SYM_OUT"

head -n 28 "$SYM_OUT"
echo "----------------------------------------------------------------"
echo "  Raw Profile    : $PROF_OUT"
echo "  Symbolized     : $SYM_OUT"
echo "  Time Taken     : $(fmt_elapsed "$(( $(date +%s) - START_TS ))")"
echo "----------------------------------------------------------------"
