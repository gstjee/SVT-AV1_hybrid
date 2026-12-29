#!/usr/bin/env bash
# Shared helpers for tools/hybrid_bench/ scripts.
# Source this file; do not execute directly.

# Format elapsed seconds as "Xm Ys (Zs)" or "Zs".
fmt_elapsed() {
    local elapsed="$1"
    if (( elapsed >= 60 )); then
        echo "$((elapsed / 60))m $((elapsed % 60))s (${elapsed}s)"
    else
        echo "${elapsed}s"
    fi
}

# Extract hybrid version string (h_vX.Y) from an encoder binary.
hybrid_ver_of() {
    local bin_dir="$1"
    local bin_exe="$2"
    LD_LIBRARY_PATH="$bin_dir" "$bin_exe" --version 2>&1 | grep -oE 'h_v[0-9]+\.[0-9]+' | head -n1 || echo 'unknown'
}

# Resolve a clip key from clips.conf (e.g., CLIP_H10S, CLIP_TESTSRC2) or a file path.
resolve_clip() {
    local tag="$1"
    local spec="$2"
    local -n out_clip_ref="$3"
    local resolved="$spec"

    if [[ "$spec" =~ ^CLIP_[A-Za-z0-9_]+$ ]]; then
        if [[ -z "${!spec:-}" ]]; then
            echo "[${tag}] ERROR: unknown clip key (not defined in clips.conf): $spec" >&2
            exit 1
        fi
        resolved="${!spec}"
    fi
    if [[ ! -f "$resolved" ]]; then
        echo "[${tag}] ERROR: clip not found: $resolved" >&2
        exit 1
    fi
    out_clip_ref="$resolved"
}

# Resolve a baseline or hybrid side from a directory, executable file, or .tar.gz tarball.
# Usage:
#   resolve_side <tag> <role:base|hyb> <dir_spec> <bin_spec> <tar_spec> <tmp_dir> <out_dir_var> <out_bin_var>
resolve_side() {
    local tag="$1"
    local role="$2"
    local dir_spec="$3"
    local bin_spec="$4"
    local tar_spec="$5"
    local tmp_dir="$6"
    local -n out_dir_ref="$7"
    local -n out_bin_ref="$8"

    if [[ -n "$bin_spec" ]]; then
        if [[ ! -x "$bin_spec" ]]; then
            echo "[${tag}] ERROR: ${role} binary not found or not executable: $bin_spec" >&2
            exit 1
        fi
        out_dir_ref="$(cd "$(dirname "$bin_spec")" && pwd)"
        out_bin_ref="$out_dir_ref/$(basename "$bin_spec")"
        echo "[${tag}] Using ${role} binary: $out_bin_ref"
    elif [[ -n "$tar_spec" ]]; then
        if [[ ! -f "$tar_spec" ]]; then
            echo "[${tag}] ERROR: ${role} tarball not found: $tar_spec" >&2
            exit 1
        fi
        local ext_dir="$tmp_dir/${role}_tar_extract"
        local flat_dir="$tmp_dir/${role}_tar_flat"
        rm -rf "$ext_dir" "$flat_dir"
        mkdir -p "$ext_dir" "$flat_dir"
        tar -xzf "$tar_spec" -C "$ext_dir"
        cp -a "$ext_dir/bin/SvtAv1EncApp" "$flat_dir/"
        if compgen -G "$ext_dir/lib/libSvtAv1Enc.so*" >/dev/null; then
            cp -a "$ext_dir"/lib/libSvtAv1Enc.so* "$flat_dir/"
        fi
        out_dir_ref="$flat_dir"
        out_bin_ref="$flat_dir/SvtAv1EncApp"
        echo "[${tag}] Using ${role} tarball: $tar_spec"
    elif [[ -f "$dir_spec" ]]; then
        if [[ ! -x "$dir_spec" ]]; then
            echo "[${tag}] ERROR: ${role} file is not executable: $dir_spec" >&2
            exit 1
        fi
        out_dir_ref="$(cd "$(dirname "$dir_spec")" && pwd)"
        out_bin_ref="$out_dir_ref/$(basename "$dir_spec")"
        echo "[${tag}] Using ${role} binary: $out_bin_ref"
    elif [[ -d "$dir_spec" ]]; then
        out_dir_ref="$(cd "$dir_spec" && pwd)"
        out_bin_ref="$out_dir_ref/SvtAv1EncApp"
        if [[ ! -x "$out_bin_ref" ]]; then
            echo "[${tag}] ERROR: ${role} binary missing in dir: $out_bin_ref" >&2
            exit 1
        fi
    else
        echo "[${tag}] ERROR: ${role} path not found: $dir_spec" >&2
        exit 1
    fi
}
