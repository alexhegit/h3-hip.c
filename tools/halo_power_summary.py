#!/usr/bin/env python3
"""Summarize a halo_power_trace.csv into idle / e2e / busy windows.

Primary metric window: e2e samples with busy_pct >= --busy-pct (default 80).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


def _f(x: str) -> float | None:
    if x is None or x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def _i(x: str) -> int | None:
    if x is None or x == "":
        return None
    try:
        return int(float(x))
    except ValueError:
        return None


def percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            t = _f(r.get("t_s", ""))
            pw = _f(r.get("power_w", ""))
            if t is None or pw is None:
                continue
            rows.append(
                {
                    "t_s": t,
                    "phase": (r.get("phase") or "").strip(),
                    "power_w": pw,
                    "busy_pct": _i(r.get("busy_pct", "")),
                    "sclk_mhz": _f(r.get("sclk_mhz", "")),
                    "temp_c": _f(r.get("temp_c", "")),
                }
            )
    return rows


def window_stats(
    rows: list[dict[str, Any]], label: str
) -> dict[str, Any]:
    if not rows:
        return {
            "window": label,
            "n_samples": 0,
            "duration_s": 0.0,
            "peak_W": None,
            "p99_W": None,
            "mean_W": None,
            "energy_J": None,
            "sclk_mean_MHz": None,
            "temp_max_C": None,
            "busy_mean_pct": None,
        }
    powers = [r["power_w"] for r in rows]
    powers_sorted = sorted(powers)
    t0 = rows[0]["t_s"]
    t1 = rows[-1]["t_s"]
    # Duration: span between first and last sample, plus one sample period
    # estimate from median delta when available.
    duration = max(0.0, t1 - t0)
    if len(rows) >= 2:
        deltas = [rows[i]["t_s"] - rows[i - 1]["t_s"] for i in range(1, len(rows))]
        deltas.sort()
        dt = deltas[len(deltas) // 2]
        duration = max(duration + dt, len(rows) * dt)
    mean = sum(powers) / len(powers)
    sclks = [r["sclk_mhz"] for r in rows if r["sclk_mhz"] is not None]
    temps = [r["temp_c"] for r in rows if r["temp_c"] is not None]
    busys = [r["busy_pct"] for r in rows if r["busy_pct"] is not None]
    return {
        "window": label,
        "n_samples": len(rows),
        "duration_s": round(duration, 3),
        "peak_W": round(max(powers), 3),
        "p99_W": round(percentile(powers_sorted, 99) or 0.0, 3),
        "mean_W": round(mean, 3),
        "energy_J": round(mean * duration, 1),
        "sclk_mean_MHz": round(sum(sclks) / len(sclks), 1) if sclks else None,
        "temp_max_C": round(max(temps), 2) if temps else None,
        "busy_mean_pct": round(sum(busys) / len(busys), 1) if busys else None,
    }


def fmt_row(s: dict[str, Any]) -> str:
    def v(key: str, suffix: str = "") -> str:
        x = s.get(key)
        if x is None:
            return "—"
        return f"{x}{suffix}"

    return (
        f"| {s['window']} | {s['n_samples']} | {v('duration_s', ' s')} | "
        f"{v('peak_W', ' W')} | {v('p99_W', ' W')} | {v('mean_W', ' W')} | "
        f"{v('energy_J', ' J')} | {v('sclk_mean_MHz', ' MHz')} | "
        f"{v('temp_max_C', ' °C')} |"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path, help="trace.csv from halo_power_trace.sh")
    ap.add_argument("--busy-pct", type=int, default=80, help="busy gate (default 80)")
    ap.add_argument("--out", type=Path, default=None, help="write Markdown summary")
    ap.add_argument("--json", type=Path, default=None, dest="json_out", help="write JSON")
    ap.add_argument("--env", type=Path, default=None, help="optional env.txt to embed")
    ap.add_argument("--exit-code", type=int, default=None, help="wrapped command exit")
    args = ap.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        print(f"halo_power_summary: no samples in {args.csv}", file=sys.stderr)
        return 1

    idle = [r for r in rows if r["phase"] == "idle"]
    e2e = [r for r in rows if r["phase"] == "e2e"]
    # Fallback if phase column missing/old: treat all as e2e after first gap.
    if not e2e and not idle:
        e2e = rows
    busy = [
        r
        for r in e2e
        if r["busy_pct"] is not None and r["busy_pct"] >= args.busy_pct
    ]

    stats = [
        window_stats(idle, "idle"),
        window_stats(e2e, "e2e"),
        window_stats(busy, f"busy>={args.busy_pct}"),
    ]

    busy_frac = 0.0
    if e2e:
        busy_frac = len(busy) / len(e2e)
    valid = busy_frac >= 0.30 and len(busy) > 0

    env_lines: list[str] = []
    if args.env and args.env.is_file():
        env_lines = args.env.read_text(encoding="utf-8").splitlines()

    lines = [
        f"# Power summary: `{args.csv}`",
        "",
        f"- samples: **{len(rows)}** total",
        f"- busy gate: `gpu_busy_percent >= {args.busy_pct}`",
        f"- busy fraction of e2e: **{busy_frac:.1%}**"
        + (" (valid)" if valid else " (**invalid**: < 30% of e2e)"),
    ]
    if args.exit_code is not None:
        lines.append(f"- wrapped exit code: `{args.exit_code}`")
    lines += [
        "",
        "| window | n | duration | peak | p99 | mean | energy | sclk mean | temp max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        lines.append(fmt_row(s))
    lines.append("")
    lines.append(
        "Primary numbers are the **busy** row (`peak_W`, `mean_W`). "
        "PPT is amdgpu GPU package power, not wall AC."
    )
    if env_lines:
        lines += ["", "## Environment", "", "```", *env_lines[:40], "```"]

    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")

    payload = {
        "csv": str(args.csv),
        "busy_pct": args.busy_pct,
        "busy_fraction_e2e": round(busy_frac, 4),
        "valid": valid,
        "exit_code": args.exit_code,
        "windows": {s["window"]: s for s in stats},
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if valid or not e2e else 0  # always 0 for summary; validity is in JSON


if __name__ == "__main__":
    raise SystemExit(main())
