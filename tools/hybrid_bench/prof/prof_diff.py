#!/usr/bin/env python3
"""Compare two symbolized SIGPROF summaries side by side.

Reports new value as % of baseline plus explicit faster/slower wording (no +/- signs).

Usage:
    prof_diff.py <base_sym_txt> <new_sym_txt> [top_n]
    prof_diff.py -h | --help
"""
import re
import sys

SYM_RE = re.compile(r"^\s*([0-9.]+)%\s+\(\s*[0-9.]+%\)\s+(\d+)\s+(\S+)\s*$")
TOTAL_RE = re.compile(r"^Total samples:\s*(\d+)")


def parse_sym(path):
    total = 0
    syms = {}
    with open(path) as f:
        for line in f:
            mt = TOTAL_RE.match(line.strip())
            if mt:
                total = int(mt.group(1))
                continue
            ms = SYM_RE.match(line)
            if ms:
                syms[ms.group(3)] = int(ms.group(2))
    return total, syms


def fmt_cmp(base, new):
    if base == 0:
        return "new"
    if new == 0:
        return "  0.00% (gone)"
    pct = 100.0 * new / base
    if new < base:
        speedup = (base / new - 1.0) * 100.0
        return f"{pct:6.2f}% ({speedup:.2f}% faster)"
    if new > base:
        slowdown = (new / base - 1.0) * 100.0
        return f"{pct:6.2f}% ({slowdown:.2f}% slower)"
    return "100.00% (unchanged)"


def main():
    if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <base_sym_txt> <new_sym_txt> [top_n]  (or --help)")
    base_path, new_path = sys.argv[1], sys.argv[2]
    top_n = int(sys.argv[3]) if len(sys.argv) >= 4 else 25

    bt, bs = parse_sym(base_path)
    nt, ns = parse_sym(new_path)
    print(f"Total samples: {bt} -> {nt}  [{fmt_cmp(bt, nt)}]\n")

    all_syms = set(bs) | set(ns)
    ranked = sorted(all_syms, key=lambda k: abs(ns.get(k, 0) - bs.get(k, 0)), reverse=True)
    print(f"{'Base':>6} {'New':>6} {'Comparison':>26}  Symbol")
    print("-" * 80)
    for sym in ranked[:top_n]:
        b = bs.get(sym, 0)
        n = ns.get(sym, 0)
        print(f"{b:6d} {n:6d} {fmt_cmp(b, n):>26}  {sym}")


if __name__ == "__main__":
    main()
