#!/usr/bin/env python3
"""Annotate a function's objdump disassembly with SIGPROF sample counts.

Usage:
    prof_disasm.py <prof_txt> <symbol_substr> [dso_path] [top_n]
"""
import collections
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SO = os.path.normpath(
    os.path.join(SCRIPT_DIR, "..", "..", "..", "HybridBin", "libSvtAv1Enc.so.4")
)


def main():
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <prof_txt> <symbol_substr> [dso_path] [top_n]")

    prof_path = sys.argv[1]
    query = sys.argv[2]
    so_path = sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_SO
    top_n = int(sys.argv[4]) if len(sys.argv) >= 5 else 15
    dso_name = os.path.basename(so_path)

    maps = []
    samples = collections.Counter()
    with open(prof_path) as f:
        for ln in f:
            p = ln.strip().split()
            if not p:
                continue
            if p[0] == "MAP":
                maps.append((int(p[1], 16), p[2] if len(p) > 2 else ""))
            elif p[0] == "S":
                samples[int(p[1], 16)] += int(p[2])
    maps.sort()
    base = next((b for b, n in maps if dso_name in n), None)
    if base is None:
        sys.exit(f"DSO {dso_name} not found in {prof_path}")

    nm = subprocess.check_output(["nm", "-n", "--defined-only", so_path], text=True)
    syms = []
    for ln in nm.splitlines():
        p = ln.split()
        if len(p) >= 3 and p[1] in ("t", "T", "w", "W"):
            syms.append((int(p[0], 16), p[2]))

    matches = [i for i, (_, n) in enumerate(syms) if query in n]
    if not matches:
        sys.exit(f"No symbol matching '{query}' in {so_path}")

    idx = matches[0]
    start, name = syms[idx]
    end = syms[idx + 1][0] if idx + 1 < len(syms) else start + 0x100
    c = {ip - base: cnt for ip, cnt in samples.items() if start <= ip - base < end}
    tot = sum(c.values())

    dis = subprocess.check_output(
        ["/usr/bin/objdump", "-d", "-M", "intel", f"--start-address={start:#x}", f"--stop-address={end:#x}", so_path],
        text=True,
    )
    stk = dis.count("[rbp-") + dis.count("[rsp+")
    divs = sum(1 for l in dis.splitlines() if "\tidiv" in l or "\tdiv " in l)
    calls = sum(1 for l in dis.splitlines() if "\tcall " in l)

    insns = {}
    div_hits = 0
    for ln in dis.splitlines():
        sp = ln.strip().split(":", 1)
        if len(sp) == 2:
            try:
                addr = int(sp[0], 16)
                insns[addr] = ln.strip()
                if ("\tidiv" in ln or "\tdiv " in ln) and addr in c:
                    div_hits += c[addr]
            except ValueError:
                pass

    print(f"=== {name} ({tot} samples, size={end - start}B, stack_refs={stk}, divs={divs}, div_hits={div_hits}, calls={calls}) ===")
    for addr, cnt in sorted(c.items(), key=lambda x: -x[1])[:top_n]:
        pct = (100.0 * cnt / tot) if tot else 0.0
        print(f"  [{cnt:4d} ({pct:5.1f}%)] {insns.get(addr, hex(addr))}")


if __name__ == "__main__":
    main()
