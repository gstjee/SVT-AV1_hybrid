"""Shared SIGPROF profile parsing and symbol loading helpers."""
import collections
import subprocess


def load_symbols(path):
    """Return sorted (addrs, names) for text/weak symbols from nm (with nm -D fallback)."""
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


def parse_prof(prof_path):
    """Parse a prof_sigprof.so text file into (meta, sorted_maps, sample_counts)."""
    maps = []
    samples = collections.Counter()
    meta = ""
    with open(prof_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "MAP":
                maps.append((int(parts[1], 16), parts[2] if len(parts) > 2 else ""))
            elif parts[0] == "S":
                samples[int(parts[1], 16)] += int(parts[2])
            elif parts[0] == "META":
                meta = line.strip()
    maps.sort()
    return meta, maps, samples
