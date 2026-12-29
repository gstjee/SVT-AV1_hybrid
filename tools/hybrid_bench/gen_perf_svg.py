#!/usr/bin/env python3
"""Generate the README performance snapshot SVG (KPI strip + grouped FPS bars)."""

import argparse
import csv
import html
import os
import re
import subprocess
import sys
import tarfile
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_TSV = os.path.join(SCRIPT_DIR, "results.tsv")
DEFAULT_DIST_TAR = os.path.join(REPO_ROOT, "dist", "svt-av1-hybrid-static.tar.gz")
DEFAULT_OUT = os.path.join(REPO_ROOT, "docs", "assets", "perf_snapshot.svg")

FONT = '-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif'


def detect_version_from_dist(tar_path=DEFAULT_DIST_TAR):
    """Extract bin/SvtAv1EncApp from dist/svt-av1-hybrid-static.tar.gz and read its hybrid version."""
    if not os.path.isfile(tar_path):
        raise SystemExit(f"Dist tarball not found: {tar_path} (pass --version explicitly)")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path, "r:gz") as tf:
            member = None
            for m in tf.getmembers():
                if m.name.endswith("bin/SvtAv1EncApp"):
                    member = m
                    break
            if member is None:
                raise SystemExit(f"bin/SvtAv1EncApp not found inside {tar_path}")
            tf.extract(member, tmp, filter="data")
            bin_path = os.path.join(tmp, member.name)
        os.chmod(bin_path, 0o755)
        out = subprocess.check_output([bin_path, "--version"], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"(h_v[0-9]+\.[0-9]+)", out)
    if not m:
        raise SystemExit(f"Could not parse hybrid version from: {out.strip()}")
    return m.group(1)


def load_latest_dist_static(tsv_path, version):
    """Find the most recent dist_static 8-bit and 10-bit rows for `version`."""
    rows_8b = []
    rows_10b = []
    with open(tsv_path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 16:
                continue
            ver = row[1]
            if f"{version}_dist_static_8b" in ver:
                rows_8b.append(row)
            elif f"{version}_dist_static_10b" in ver:
                rows_10b.append(row)
    if not rows_8b or not rows_10b:
        raise SystemExit(
            f"Could not find both {version}_dist_static_8b and "
            f"{version}_dist_static_10b rows in {tsv_path}"
        )
    return rows_8b[-1], rows_10b[-1]


def build_svg(version, r8, r10, subtitle):
    b_fps8 = float(r8[7])
    h_fps8 = float(r8[8])
    b_u8 = float(r8[14])
    h_u8 = float(r8[15])

    b_fps10 = float(r10[7])
    h_fps10 = float(r10[8])
    b_u10 = float(r10[14])
    h_u10 = float(r10[15])

    fps8_faster = (h_fps8 / b_fps8 - 1.0) * 100.0
    fps10_faster = (h_fps10 / b_fps10 - 1.0) * 100.0
    u8_less = (1.0 - h_u8 / b_u8) * 100.0
    u10_less = (1.0 - h_u10 / b_u10) * 100.0

    # Scale FPS bars so the longest bar sits neatly at ~533px
    max_fps = max(b_fps8, h_fps8, b_fps10, h_fps10)
    scale = 533.0 / max_fps

    badge = f"{version} dist/static"
    bw = int(len(badge) * 6.8 + 20)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="880" height="284" viewBox="0 0 880 284" font-family='{FONT}'>
  <defs>
    <linearGradient id="grad_perf_light" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0969da"/>
      <stop offset="100%" stop-color="#1a7f37"/>
    </linearGradient>
  </defs>
  <rect x="0.5" y="0.5" width="879" height="283" rx="12" fill="#ffffff" stroke="#8c959f" stroke-width="1.2"/>
  <rect x="24" y="18" width="{bw}" height="24" rx="12" fill="#ddf4ff" stroke="#54aeff"/>
  <text x="{24 + bw / 2:.1f}" y="34" fill="#0969da" font-size="11.5" font-weight="700" text-anchor="middle">{html.escape(badge)}</text>
  <text x="{24 + bw + 14}" y="34" fill="#57606a" font-size="11.5">{html.escape(subtitle)}</text>

  <rect x="24" y="56" width="199" height="82" rx="10" fill="#f6f8fa" stroke="#8c959f" stroke-width="1"/>
  <text x="123.5" y="83" fill="#1f2328" font-size="12" font-weight="600" text-anchor="middle">8-bit Enc FPS</text>
  <text x="123.5" y="116" fill="#1a7f37" font-size="22" font-weight="800" text-anchor="middle">{fps8_faster:.2f}% faster</text>

  <rect x="235" y="56" width="199" height="82" rx="10" fill="#f6f8fa" stroke="#8c959f" stroke-width="1"/>
  <text x="334.5" y="79" fill="#1f2328" font-size="12" font-weight="600" text-anchor="middle">8-bit User CPU</text>
  <text x="334.5" y="107" fill="#0969da" font-size="22" font-weight="800" text-anchor="middle">{u8_less:.2f}% less</text>
  <text x="334.5" y="127" fill="#57606a" font-size="11" text-anchor="middle">{b_u8:.2f} → {h_u8:.2f} s</text>

  <rect x="446" y="56" width="199" height="82" rx="10" fill="#f6f8fa" stroke="#8c959f" stroke-width="1"/>
  <text x="545.5" y="83" fill="#1f2328" font-size="12" font-weight="600" text-anchor="middle">10-bit Enc FPS</text>
  <text x="545.5" y="116" fill="#1a7f37" font-size="22" font-weight="800" text-anchor="middle">{fps10_faster:.2f}% faster</text>

  <rect x="657" y="56" width="199" height="82" rx="10" fill="#f6f8fa" stroke="#8c959f" stroke-width="1"/>
  <text x="756.5" y="79" fill="#1f2328" font-size="12" font-weight="600" text-anchor="middle">10-bit User CPU</text>
  <text x="756.5" y="107" fill="#0969da" font-size="22" font-weight="800" text-anchor="middle">{u10_less:.2f}% less</text>
  <text x="756.5" y="127" fill="#57606a" font-size="11" text-anchor="middle">{b_u10:.2f} → {h_u10:.2f} s</text>

  <text x="24" y="180" fill="#1f2328" font-size="13" font-weight="700">8-bit FPS</text>
  <text x="116" y="174" fill="#57606a" font-size="11.5">Baseline</text>
  <rect x="176" y="162" width="{b_fps8 * scale:.0f}" height="16" rx="4" fill="#d0d7de"/>
  <text x="{176 + b_fps8 * scale + 10:.0f}" y="174" fill="#424a53" font-size="12">{b_fps8:.3f} fps</text>
  <text x="116" y="198" fill="#0969da" font-size="11.5" font-weight="600">{html.escape(version)}</text>
  <rect x="176" y="186" width="{h_fps8 * scale:.0f}" height="16" rx="4" fill="url(#grad_perf_light)"/>
  <text x="{176 + h_fps8 * scale + 10:.0f}" y="198" fill="#1a7f37" font-size="12" font-weight="700">{h_fps8:.3f} ({fps8_faster:.2f}% faster)</text>

  <line x1="24" y1="218" x2="856" y2="218" stroke="#d0d7de"/>

  <text x="24" y="252" fill="#1f2328" font-size="13" font-weight="700">10-bit FPS</text>
  <text x="116" y="246" fill="#57606a" font-size="11.5">Baseline</text>
  <rect x="176" y="234" width="{b_fps10 * scale:.0f}" height="16" rx="4" fill="#d0d7de"/>
  <text x="{176 + b_fps10 * scale + 10:.0f}" y="246" fill="#424a53" font-size="12">{b_fps10:.3f} fps</text>
  <text x="116" y="270" fill="#0969da" font-size="11.5" font-weight="600">{html.escape(version)}</text>
  <rect x="176" y="258" width="{h_fps10 * scale:.0f}" height="16" rx="4" fill="url(#grad_perf_light)"/>
  <text x="{176 + h_fps10 * scale + 10:.0f}" y="270" fill="#1a7f37" font-size="12" font-weight="700">{h_fps10:.3f} ({fps10_faster:.2f}% faster)</text>
</svg>
'''


def main():
    p = argparse.ArgumentParser(
        description="Generate the README KPI + FPS bar SVG chart from tools/hybrid_bench/results.tsv."
    )
    p.add_argument(
        "--version",
        default=None,
        help="Hybrid version tag (e.g. h_v3.4; default: auto-detect from dist/svt-av1-hybrid-static.tar.gz)",
    )
    p.add_argument("--tsv", default=DEFAULT_TSV, help="Path to results.tsv")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output SVG path (default: docs/assets/perf_snapshot.svg)")
    p.add_argument(
        "--subtitle",
        default="H_10s.y4m (1080p) · Preset 5 · CRF 34 · 15W TDP Lock · vs OriginalBin/ffmpeg_builds · 1w 8r",
        help="Subtitle line shown under the version badge",
    )
    args = p.parse_args()

    version = args.version or detect_version_from_dist()
    r8, r10 = load_latest_dist_static(args.tsv, version)
    svg = build_svg(version, r8, r10, args.subtitle)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote {args.out} (version={version})")


if __name__ == "__main__":
    sys.exit(main())
