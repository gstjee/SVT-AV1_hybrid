#!/usr/bin/env python3
"""Symbolize a prof_sigprof.so output file into per-DSO and top-N symbol tables.

Usage:
    symbolize.py <prof_txt> [main_binary_path] [top_n]
"""
import bisect
import collections
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAIN_BIN = os.path.normpath(
    os.path.join(SCRIPT_DIR, "..", "..", "..", "HybridBin", "SvtAv1EncApp")
)


def load_symbols(path):
    for cmd in (["nm", "-n", "--defined-only", path], ["nm", "-D", "-n", "--defined-only", path]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            out = ""
        addrs, names = [], []
        for ln in out.splitlines():
            p = ln.split()
            if len(p) >= 3 and p[1] in ("t", "T", "w", "W"):
                addrs.append(int(p[0], 16))
                names.append(p[2])
        if addrs:
            return addrs, names
    return [], []


def main():
    if len(sys.argv) < 2:
        sys.exit(f"Usage: {sys.argv[0]} <prof_txt> [main_binary_path] [top_n]")

    prof_path = sys.argv[1]
    main_bin = sys.argv[2] if len(sys.argv) >= 3 else os.environ.get("PROF_MAIN_BIN", DEFAULT_MAIN_BIN)
    top_n = int(sys.argv[3]) if len(sys.argv) >= 4 else 60

    maps = []
    samples = collections.Counter()
    meta = ""
    with open(prof_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "MAP":
                base = int(parts[1], 16)
                name = parts[2] if len(parts) > 2 else ""
                maps.append((base, name))
            elif parts[0] == "S":
                samples[int(parts[1], 16)] += int(parts[2])
            elif parts[0] == "META":
                meta = line.strip()

    print(meta)
    maps.sort()
    symtabs = {}
    for base, name in maps:
        path = main_bin if name == "<main>" else name
        if not path.startswith("/"):
            continue
        addrs, names = load_symbols(path)
        symtabs[base] = (os.path.basename(path), addrs, names)

    map_bases = [m[0] for m in maps]
    by_sym = collections.Counter()
    by_dso = collections.Counter()
    total = sum(samples.values())
    for ip, cnt in samples.items():
        idx = bisect.bisect_right(map_bases, ip) - 1
        if idx < 0:
            by_sym[f"<unmapped:{ip:#x}>"] += cnt
            continue
        base = map_bases[idx]
        info = symtabs.get(base)
        if not info:
            by_sym[f"<other:{ip:#x}>"] += cnt
            continue
        dso, addrs, names = info
        by_dso[dso] += cnt
        off = ip - base
        if addrs:
            si = bisect.bisect_right(addrs, off) - 1
            if si >= 0 and (off - addrs[si]) < 0x100000:
                sym = names[si]
            else:
                sym = f"{dso}+{off:#x}"
        else:
            sym = f"{dso}+{off:#x}"
        by_sym[sym] += cnt

    print(f"\nTotal samples: {total}")
    print("=== By DSO ===")
    for dso, cnt in by_dso.most_common(10):
        print(f"  {100.0 * cnt / total:6.2f}%  {cnt:6d}  {dso}")

    print(f"\n=== Top {top_n} Symbols ===")
    cum = 0
    for sym, cnt in by_sym.most_common(top_n):
        cum += cnt
        print(f"  {100.0 * cnt / total:5.2f}%  ({100.0 * cum / total:5.1f}%)  {cnt:5d}  {sym}")


if __name__ == "__main__":
    main()
