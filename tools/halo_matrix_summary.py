#!/usr/bin/env python3
"""Summarize tools/halo_matrix.sh logs as a Markdown table.

Reads docs/perf-runs/gfx1151-<tag>-<case>.log and gfx1151-<tag>-matrix.tsv and
prints one row per case: process E2E, denoise wall, SDPA / linear seconds in
denoise, video decode (full VAE or TAEH3), peak GiB, MP4 md5.

Usage: tools/halo_matrix_summary.py [TAG]   (default: newest tag found)
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERF = os.path.join(ROOT, "docs", "perf-runs")


def newest_tag():
    tags = set()
    for p in glob.glob(os.path.join(PERF, "gfx1151-*-matrix.tsv")):
        m = re.match(r"gfx1151-(.+)-matrix\.tsv", os.path.basename(p))
        if m:
            tags.add(m.group(1))
    return sorted(tags)[-1] if tags else None


def f(x):
    return float(x) if x is not None else None


def parse(path):
    text = open(path, errors="replace").read().replace("\r", "\n")
    out = {}
    m = re.findall(r"^E2E ([0-9.]+) s", text, re.M)
    out["e2e"] = f(m[-1]) if m else None
    lines = text.split("\n")
    peak = 0.0
    for i, ln in enumerate(lines):
        if not ln.startswith("h3 profile:"):
            continue
        pk = re.search(r"peak=\s*([0-9.]+)GiB", ln)
        if pk and "H3 DiT" in ln:
            peak = max(peak, float(pk.group(1)))
        if "H3 DiT" in ln and "denoise" in ln and "wall=" in ln:
            w = re.search(r"wall=\s*([0-9.]+)s", ln)
            out["denoise"] = f(w.group(1)) if w else None
            for nxt in lines[i + 1:i + 3]:
                oc = re.search(r"linear=\s*([0-9.]+)s sdpa=\s*([0-9.]+)s", nxt)
                if oc and "op-classes" in nxt:
                    out["linear"], out["sdpa"] = float(oc.group(1)), float(oc.group(2))
                    break
        if "video VAE decoder" in ln and " total " in ln:
            w = re.search(r"wall=\s*([0-9.]+)s", ln)
            if w:
                out["decode"] = ("VAE", float(w.group(1)))
    tae = re.search(r"TAEH3 decoded \d+ frames .* in ([0-9.]+)s", text)
    if tae:
        out["decode"] = ("TAEH3", float(tae.group(1)))
    out["peak"] = peak or None
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else newest_tag()
    if not tag:
        sys.exit("no gfx1151-*-matrix.tsv found")
    md5 = {}
    tsv = os.path.join(PERF, f"gfx1151-{tag}-matrix.tsv")
    if os.path.exists(tsv):
        for row in open(tsv).read().splitlines()[1:]:
            c = row.split("\t")
            if len(c) >= 3:
                md5[c[0]] = c[2]
    print("| case | E2E s | denoise s | SDPA / linear s | decode s | peak GiB | md5 |")
    print("|---|---:|---:|---|---|---:|---|")
    for path in sorted(glob.glob(os.path.join(PERF, f"gfx1151-{tag}-*.log"))):
        name = os.path.basename(path)[len(f"gfx1151-{tag}-"):-4]
        if not re.match(r"(5s|15s)-", name):
            continue
        r = parse(path)
        if r.get("e2e") is None:
            continue
        dec = r.get("decode")
        print("| {} | {:.1f} | {} | {} | {} | {} | `{}…` |".format(
            name, r["e2e"],
            "{:.1f}".format(r["denoise"]) if r.get("denoise") else "—",
            "{:.1f} / {:.1f}".format(r["sdpa"], r["linear"]) if "sdpa" in r else "—",
            "{} {:.1f}".format(dec[0], dec[1]) if dec else "—",
            "{:.1f}".format(r["peak"]) if r.get("peak") else "—",
            md5.get(name, "")[:8]))


if __name__ == "__main__":
    main()
