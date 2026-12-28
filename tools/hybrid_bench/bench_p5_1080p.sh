#!/usr/bin/env bash
set -euo pipefail

# Interleaved Preset 5 @ 1080p benchmark: OriginalBin_LTO_on_PGO_off vs HybridBin.
# Measures wall, enc_fps, user CPU, sys CPU, cpu%, avg cpuMHz, and max temp (maxC).
# Alternates base/hyb vs hyb/base each round to cancel thermal/turbo drift.
# Outlier policy: checks wall and fps (>4% off median); reruns up to 2 times, accepting if both are <=6% off median, else drops.
#
# Usage:
#   ./tools/hybrid_bench/bench_p5_1080p.sh [clip_key_or_path] [extra hybrid flags...]
# Clip keys: CLIP_H10S (default), CLIP_TESTSRC2, CLIP_1080P, CLIP_720P, or absolute path
# Env overrides:
#   BASE_DIR=... HYB_DIR=... HYB_TAR=dist/svt-av1-hybrid-static.tar.gz NO_LOG=1 RUNS=4 WARMUP=2 CRF=34 KEYINT="" PRESET=5 FRAMES="" LABEL="h_v1.0"

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
# shellcheck source=/dev/null
source "$BENCH_DIR/clips.conf"
# shellcheck source=/dev/null
source "$BENCH_DIR/power_env.sh"

BASE_DIR="${BASE_DIR:-$REPO_ROOT/OriginalBin_LTO_on_PGO_off}"
HYB_DIR="${HYB_DIR:-$REPO_ROOT/HybridBin}"
HYB_TAR="${HYB_TAR:-}"
NO_LOG="${NO_LOG:-0}"
RESULTS="$BENCH_DIR/results.tsv"
TMP_DIR="$BENCH_DIR/tmp_bench"
mkdir -p "$TMP_DIR"

if [[ -n "$HYB_TAR" ]]; then
    if [[ ! -f "$HYB_TAR" ]]; then
        echo "[bench] ERROR: HYB_TAR not found: $HYB_TAR" >&2
        exit 1
    fi
    HYB_TAR_DIR="$TMP_DIR/hyb_tar_extract"
    HYB_TAR_FLAT="$TMP_DIR/hyb_tar_flat"
    rm -rf "$HYB_TAR_DIR" "$HYB_TAR_FLAT"
    mkdir -p "$HYB_TAR_DIR" "$HYB_TAR_FLAT"
    tar -xzf "$HYB_TAR" -C "$HYB_TAR_DIR"
    cp -a "$HYB_TAR_DIR/bin/SvtAv1EncApp" "$HYB_TAR_FLAT/"
    if compgen -G "$HYB_TAR_DIR/lib/libSvtAv1Enc.so*" >/dev/null; then
        cp -a "$HYB_TAR_DIR"/lib/libSvtAv1Enc.so* "$HYB_TAR_FLAT/"
    fi
    HYB_DIR="$HYB_TAR_FLAT"
    echo "[bench] Using dist tarball: $HYB_TAR"
fi

CLIP_ARG="${1:-CLIP_H10S}"
if [[ $# -gt 0 ]]; then shift; fi
HYB_FLAGS=("$@")

case "$CLIP_ARG" in
    CLIP_H10S)     CLIP="$CLIP_H10S" ;;
    CLIP_TESTSRC2) CLIP="$CLIP_TESTSRC2" ;;
    CLIP_1080P)    CLIP="$CLIP_1080P" ;;
    CLIP_720P)     CLIP="$CLIP_720P" ;;
    *)             CLIP="$CLIP_ARG" ;;
esac

PRESET="${PRESET:-$DEFAULT_PRESET}"
CRF="${CRF:-$DEFAULT_CRF}"
KEYINT="${KEYINT-$DEFAULT_KEYINT}"
WARMUP="${WARMUP:-2}"
RUNS="${RUNS:-4}"
FRAMES="${FRAMES:-}"
OUTPUT_DEPTH="${OUTPUT_DEPTH:-}"

COMMON_ARGS=(--preset "$PRESET" --crf "$CRF" --no-progress 1)
if [[ -n "$KEYINT" ]]; then COMMON_ARGS+=(--keyint "$KEYINT"); fi
if [[ -n "$FRAMES" ]]; then COMMON_ARGS+=(--frames "$FRAMES"); fi
if [[ -n "$OUTPUT_DEPTH" ]]; then COMMON_ARGS+=(--output-depth "$OUTPUT_DEPTH"); fi
KEYINT_LOG="${KEYINT:-default}"
CLIP_NAME="$(basename "$CLIP")"
FLAG_STR="${HYB_FLAGS[*]:-none}"
BENCH_START_TS="$(date +%s)"

if [[ ! -f "$CLIP" ]]; then
    echo "[bench] ERROR: clip not found: $CLIP" >&2
    exit 1
fi

power_env_save
echo "[bench] Setting fan level 3 and cpuguard 15 15 100 --override-conf..."
trap 'rm -rf "$TMP_DIR"; power_env_restore 0' EXIT
fan_yoga_gen6 level 3 >/dev/null
cpuguard set 15 15 100 --override-conf >/dev/null
sleep 2

if [[ ! -f "$RESULTS" ]]; then
    printf "date\tversion\tflags\tclip\tpreset\tcrf\tkeyint\tbase_fps\thyb_fps\tdelta_pct\tbase_sec\thyb_sec\tsha256_match\tivf_sha256\tbase_user\thyb_user\tuser_delta_pct\tbase_cpu_pct\thyb_cpu_pct\tbase_mhz\thyb_mhz\tbase_maxc\thyb_maxc\n" > "$RESULTS"
fi

HYB_VER="$(LD_LIBRARY_PATH="$HYB_DIR" "$HYB_DIR/SvtAv1EncApp" --version 2>&1 | grep -oE 'h_v[0-9]+\.[0-9]+' | head -n1 || echo 'unknown')"
LABEL="${LABEL:-$HYB_VER}"

# Run one encode and echo: wall|fps|user|sys|cpu_pct|cpu_mhz|max_c|hash
run_one() {
    local name="$1"
    local bin_dir="$2"
    shift 2
    local out_ivf="$TMP_DIR/${name}.ivf"
    local log_file="$TMP_DIR/${name}.log"
    local flog="$TMP_DIR/${name}.freq"
    local extra=("$@")

    rm -f "$flog"
    (
        while true; do
            local cf tp
            cf="$(awk '{s+=$1; n++} END{if(n) printf "%.0f", s/n/1000; else print 0}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)"
            tp="$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -n1 || echo 0)"
            echo "$cf $tp" >> "$flog"
            sleep 0.2
        done
    ) &
    local spid=$!

    /usr/bin/time -f "TIME wall=%e user=%U sys=%S cpu=%P" \
        env LD_LIBRARY_PATH="$bin_dir" "$bin_dir/SvtAv1EncApp" \
        "${COMMON_ARGS[@]}" -i "$CLIP" -b "$out_ivf" "${extra[@]}" >"$log_file" 2>&1

    kill "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true

    local tline wall user sys cpup fps mhz maxc hash
    tline="$(grep '^TIME ' "$log_file" | tail -n1 || true)"
    wall="$(echo "$tline" | sed -n 's/.*wall=\([0-9.]*\).*/\1/p')"
    user="$(echo "$tline" | sed -n 's/.*user=\([0-9.]*\).*/\1/p')"
    sys="$(echo "$tline"  | sed -n 's/.*sys=\([0-9.]*\).*/\1/p')"
    cpup="$(echo "$tline" | sed -n 's/.*cpu=\([0-9]*\)%.*/\1/p')"
    fps="$(grep -oE '[0-9]+\.[0-9]+ fps' "$log_file" | tail -n1 | awk '{print $1}' || echo '0')"
    if [[ -z "$fps" ]]; then fps="0"; fi
    read -r mhz maxc < <(awk '{c+=$1; t+=$2; n++} END{if(n) printf "%.0f %.1f", c/n, t/n/1000; else print "0 0.0"}' "$flog" 2>/dev/null)
    hash="$(sha256sum "$out_ivf" | awk '{print $1}')"
    echo "${wall}|${fps}|${user}|${sys}|${cpup}|${mhz}|${maxc}|${hash}"
}

median_col() {
    awk '{a[NR]=$1} END{
        if (NR==0) { print "0"; exit }
        # simple insertion sort
        for (i=2; i<=NR; i++) {
            k=a[i]; j=i-1
            while (j>=1 && a[j]>k) { a[j+1]=a[j]; j-- }
            a[j+1]=k
        }
        if (NR%2==1) printf "%.4f", a[(NR+1)/2]
        else printf "%.4f", (a[NR/2]+a[NR/2+1])/2.0
    }'
}

echo "[bench] Clip=$CLIP_NAME preset=$PRESET crf=$CRF keyint=$KEYINT_LOG warmup=$WARMUP runs=$RUNS interleaved=1 version=$LABEL flags='$FLAG_STR'"

# Warmup alternating to bring package cleanly to steady thermal state
for ((w = 1; w <= WARMUP; w++)); do
    LD_LIBRARY_PATH="$BASE_DIR" "$BASE_DIR/SvtAv1EncApp" "${COMMON_ARGS[@]}" -i "$CLIP" -b "$TMP_DIR/w_base.ivf" >/dev/null 2>&1
    LD_LIBRARY_PATH="$HYB_DIR"  "$HYB_DIR/SvtAv1EncApp"  "${COMMON_ARGS[@]}" -i "$CLIP" -b "$TMP_DIR/w_hyb.ivf"  "${HYB_FLAGS[@]}" >/dev/null 2>&1
done

declare -a BASE_ROWS=()
declare -a HYB_ROWS=()
BASE_HASH=""
HYB_HASH=""

for ((r = 1; r <= RUNS; r++)); do
    if (( r % 2 == 1 )); then
        row_b="$(run_one base "$BASE_DIR")"
        row_h="$(run_one hyb  "$HYB_DIR" "${HYB_FLAGS[@]}")"
    else
        row_h="$(run_one hyb  "$HYB_DIR" "${HYB_FLAGS[@]}")"
        row_b="$(run_one base "$BASE_DIR")"
    fi
    BASE_ROWS+=("$row_b")
    HYB_ROWS+=("$row_h")
    IFS='|' read -r bw bf bu bs bc bm bt bh <<< "$row_b"
    IFS='|' read -r hw hf hu hs hc hm ht hh <<< "$row_h"
    BASE_HASH="$bh"
    HYB_HASH="$hh"
    order="B->H"; if (( r % 2 == 0 )); then order="H->B"; fi
    echo "  [round $r/$RUNS $order] BASE wall=${bw}s fps=${bf} user=${bu}s cpu=${bc}% ${bm}MHz ${bt}C | HYB wall=${hw}s fps=${hf} user=${hu}s cpu=${hc}% ${hm}MHz ${ht}C"
done

# Outlier detection (>4% off median wall or fps): rerun up to 2 times; accept if both <=6% off median, else drop
filter_and_rerun() {
    local tag="$1"
    local dir="$2"
    shift 2
    local -n rows_ref="$1"
    shift 1
    local extra=("$@")

    local init_med_w init_med_f
    init_med_w="$(for row in "${rows_ref[@]}"; do echo "$row" | cut -d'|' -f1; done | median_col)"
    init_med_f="$(for row in "${rows_ref[@]}"; do echo "$row" | cut -d'|' -f2; done | median_col)"
    local -a clean=()
    for ((i = 0; i < ${#rows_ref[@]}; i++)); do
        local row="${rows_ref[$i]}"
        local w f dev_w dev_f
        w="$(echo "$row" | cut -d'|' -f1)"
        f="$(echo "$row" | cut -d'|' -f2)"
        dev_w="$(awk -v x="$w" -v m="$init_med_w" 'BEGIN{if(m==0){print 0;exit} d=(x-m)/m; if(d<0)d=-d; printf "%.4f", d}')"
        dev_f="$(awk -v x="$f" -v m="$init_med_f" 'BEGIN{if(m==0){print 0;exit} d=(x-m)/m; if(d<0)d=-d; printf "%.4f", d}')"
        if awk -v dw="$dev_w" -v df="$dev_f" 'BEGIN{exit !(dw > 0.04 || df > 0.04)}'; then
            echo "  [outlier $tag r$((i+1))] wall=${w}s (${dev_w} vs med ${init_med_w}s), fps=${f} (${dev_f} vs med ${init_med_f}) -> up to 2 reruns" >&2
            local accepted=0
            local attempt
            for attempt in 1 2; do
                local rr rw rf rdev_w rdev_f
                rr="$(run_one "$tag" "$dir" "${extra[@]}")"
                rw="$(echo "$rr" | cut -d'|' -f1)"
                rf="$(echo "$rr" | cut -d'|' -f2)"
                rdev_w="$(awk -v x="$rw" -v m="$init_med_w" 'BEGIN{if(m==0){print 0;exit} d=(x-m)/m; if(d<0)d=-d; printf "%.4f", d}')"
                rdev_f="$(awk -v x="$rf" -v m="$init_med_f" 'BEGIN{if(m==0){print 0;exit} d=(x-m)/m; if(d<0)d=-d; printf "%.4f", d}')"
                if awk -v dw="$rdev_w" -v df="$rdev_f" 'BEGIN{exit !(dw <= 0.06 && df <= 0.06)}'; then
                    echo "  [replace $tag r$((i+1)) attempt $attempt] rerun wall=${rw}s (${rdev_w}), fps=${rf} (${rdev_f}) accepted (<=6%)" >&2
                    clean+=("$rr")
                    accepted=1
                    break
                else
                    echo "  [retry $tag r$((i+1)) attempt $attempt] rerun wall=${rw}s (${rdev_w}), fps=${rf} (${rdev_f}) >6% off med" >&2
                fi
            done
            if [[ "$accepted" -eq 0 ]]; then
                echo "  [drop $tag r$((i+1))] still >6% off med after 2 reruns -> skipped" >&2
            fi
        else
            clean+=("$row")
        fi
    done
    if [[ ${#clean[@]} -eq 0 ]]; then clean=("${rows_ref[@]}"); fi
    rows_ref=("${clean[@]}")
}

filter_and_rerun base "$BASE_DIR" BASE_ROWS
filter_and_rerun hyb  "$HYB_DIR"  HYB_ROWS "${HYB_FLAGS[@]}"

stats_of() {
    local -n arr="$1"
    local c1 c2 c3 c5 c6 c7
    c1="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f1; done | median_col)"
    c2="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f2; done | median_col)"
    c3="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f3; done | median_col)"
    c5="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f5; done | median_col)"
    c6="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f6; done | median_col)"
    c7="$(for r in "${arr[@]}"; do echo "$r" | cut -d'|' -f7; done | median_col)"
    echo "${c1}|${c2}|${c3}|${c5}|${c6}|${c7}"
}

IFS='|' read -r BASE_SEC BASE_FPS BASE_USER BASE_CPU BASE_MHZ BASE_MAXC <<< "$(stats_of BASE_ROWS)"
IFS='|' read -r HYB_SEC  HYB_FPS  HYB_USER  HYB_CPU  HYB_MHZ  HYB_MAXC  <<< "$(stats_of HYB_ROWS)"

DELTA_PCT="$(awk -v b="$BASE_SEC" -v h="$HYB_SEC" 'BEGIN { printf "%+.2f", ((b/h) - 1.0) * 100.0 }')"
WALL_DELTA="$(awk -v b="$BASE_SEC" -v h="$HYB_SEC" 'BEGIN { printf "%+.2f", ((h-b)/b) * 100.0 }')"
FPS_DELTA="$(awk -v b="$BASE_FPS" -v h="$HYB_FPS" 'BEGIN { printf "%+.2f", ((h/b) - 1.0) * 100.0 }')"
USER_DELTA="$(awk -v b="$BASE_USER" -v h="$HYB_USER" 'BEGIN { printf "%+.2f", ((h-b)/b) * 100.0 }')"
MATCH="NO"
if [[ "$BASE_HASH" == "$HYB_HASH" ]]; then MATCH="YES"; fi

NOW="$(date '+%Y-%m-%d %H:%M:%S')"
LOG_MSG="$RESULTS"
if [[ "$NO_LOG" -eq 1 ]]; then
    LOG_MSG="(skipped, NO_LOG=1)"
else
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%.0f\t%.0f\t%.0f\t%.0f\t%.1f\t%.1f\n" \
        "$NOW" "$LABEL" "$FLAG_STR" "$CLIP_NAME" "$PRESET" "$CRF" "$KEYINT_LOG" \
        "$BASE_FPS" "$HYB_FPS" "$DELTA_PCT" "$BASE_SEC" "$HYB_SEC" "$MATCH" "$HYB_HASH" \
        "$BASE_USER" "$HYB_USER" "$USER_DELTA" "$BASE_CPU" "$HYB_CPU" "$BASE_MHZ" "$HYB_MHZ" "$BASE_MAXC" "$HYB_MAXC" >> "$RESULTS"
fi

BENCH_ELAPSED=$(( $(date +%s) - BENCH_START_TS ))
if (( BENCH_ELAPSED >= 60 )); then
    TIME_TAKEN_STR="$((BENCH_ELAPSED / 60))m $((BENCH_ELAPSED % 60))s (${BENCH_ELAPSED}s)"
else
    TIME_TAKEN_STR="${BENCH_ELAPSED}s"
fi

echo "----------------------------------------------------------------"
printf "  Baseline (n=%d) : %.4fs (%.3f fps) | user=%.2fs cpu=%.0f%% %.0fMHz %.1fC | sha=%s...\n" \
    "${#BASE_ROWS[@]}" "$BASE_SEC" "$BASE_FPS" "$BASE_USER" "$BASE_CPU" "$BASE_MHZ" "$BASE_MAXC" "${BASE_HASH:0:16}"
printf "  Hybrid   (n=%d) : %.4fs (%.3f fps) | user=%.2fs cpu=%.0f%% %.0fMHz %.1fC | sha=%s...\n" \
    "${#HYB_ROWS[@]}" "$HYB_SEC" "$HYB_FPS" "$HYB_USER" "$HYB_CPU" "$HYB_MHZ" "$HYB_MAXC" "${HYB_HASH:0:16}"
echo "  Delta          : wall ${WALL_DELTA}% | fps ${FPS_DELTA}% | user CPU ${USER_DELTA}% | Bit-exact: ${MATCH}"
echo "  Logged         : $LOG_MSG"
echo "  Time Taken     : $TIME_TAKEN_STR"
echo "----------------------------------------------------------------"

rm -rf "$TMP_DIR"
if [[ "$MATCH" != "YES" ]]; then
    exit 1
fi
