#!/usr/bin/env python3
"""Symbolize a prof_sigprof.so output file into per-DSO and top-N symbol tables.

Usage:
    symbolize.py <prof_txt> [main_binary_path] [top_n]
    symbolize.py -h | --help

Env overrides:
    PROF_MAIN_BIN  Default main binary path if omitted (default: HybridBin/SvtAv1EncApp)
"""
import bisect
import collections
import os
import sys

from prof_common import load_symbols, parse_prof

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAIN_BIN = os.path.normpath(
    os.path.join(SCRIPT_DIR, "..", "..", "..", "HybridBin", "SvtAv1EncApp")
)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return
    if len(sys.argv) < 2:
        sys.exit(f"Usage: {sys.argv[0]} <prof_txt> [main_binary_path] [top_n]  (or --help)")

    prof_path = sys.argv[1]
    main_bin = sys.argv[2] if len(sys.argv) >= 3 else os.environ.get("PROF_MAIN_BIN", DEFAULT_MAIN_BIN)
    top_n = int(sys.argv[3]) if len(sys.argv) >= 4 else 60

    meta, maps, samples = parse_prof(prof_path)
    print(meta)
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
