# gfx1151 dense PPT power (2026-12-18)

Strix Halo (AMD Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151) GPU package
power for every-step dense T2VA. Sensor is amdgpu hwmon `power1_input`
(label **PPT**, µW). This is **GPU package power**, not wall AC and not
full SoC/CPU/DRAM draw. Sampling: 10 Hz via
[`tools/halo_power_trace.sh`](../../tools/halo_power_trace.sh);
summary via [`tools/halo_power_summary.py`](../../tools/halo_power_summary.py).

Primary window: samples while `gpu_busy_percent >= 80` during the `h3`
process (same busy gate as the R9700 ComfyUI compare). E2E (whole process)
is secondary.

## Environment

| item | value |
| --- | --- |
| host | unilab |
| git | `a056018` |
| HIP / ROCm | 7.2.53211-e1a6bc5663 |
| kernel | 7.0.0-44-generic |
| sensor | `/sys/class/hwmon/hwmon5` PPT + `card0` `gpu_busy_percent` |
| `power1_cap` | not exposed |
| model | `/home/amd/HF-MODELS/MiniMax-H3` |
| `H3_STEP_CACHE` | `off` (required; gfx1151 defaults to tea) |
| INT8 DiT | default on |
| seed | 42 |

## Workload

Matrix case `5s-dense`:

```bash
H3_STEP_CACHE=off ./tools/halo_power_trace.sh --tag 5s-dense-rN --idle-sec 30 --hz 10 -- \
  ./h3 -d "$H3_MODEL" \
  -p "Cinematic push-in on a starship bridge: ..." \
  --width 832 --height 480 --seconds 5 \
  --steps 50 --layers 50 --reuse 1 --seed 42 \
  -o outputs/power/5s-dense-rN.mp4
```

No token-reduction, FBC, Sol-Attn, FastH3, or Pika. Three warm runs after a
short `--steps 10` dry-run that warmed the disk cache. All three MP4s share
md5 `eb8180f74420567031bb4ac64e4b5614`.

## Results (busy ≥ 80%)

| run | peak (W) | p99 (W) | mean (W) | e2e (s) | busy frac | sclk mean (MHz) | temp max (°C) | idle mean (W) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1 | 117.116 | 85.619 | 85.055 | 1723.8 | 97.6% | 2361 | 89 | 15.8 |
| r2 | 118.129 | 85.574 | 85.051 | 1700.6 | 98.8% | 2362 | 89 | 16.8 |
| r3 | 117.022 | 85.547 | 85.049 | 1702.2 | 98.8% | 2360 | 90 | 17.8 |
| **median** | **117.116** | **85.574** | **85.051** | **1702.2** | — | — | — | — |

**Headline (median busy window):** peak **117.1 W**, average **85.1 W**.

Busy fraction of e2e is ≥ 97% on every warm run (valid ≫ 30% gate). Peak
sits at the ~117 W PPT wall previously noted for Halo; mean sclk during busy
is ~2.36 GHz with edge temp peaking ~89–90 °C.

### Secondary: whole-process (e2e) window

| run | peak (W) | mean (W) | duration (s) |
| --- | ---: | ---: | ---: |
| r1 | 117.116 | 83.937 | 1723.8 |
| r2 | 118.129 | 84.652 | 1700.6 |
| r3 | 117.022 | 84.630 | 1702.2 |

E2E mean is only ~0.4 W below busy mean here because warm disk-cache hits
keep load phases short relative to denoise.

## Method notes

- Dry-run (`--steps 10`, tag `dry-5s-steps10`): busy peak 118.0 W, mean
  85.3 W, busy frac 81.7% — sensors and busy gate validated before the
  50-step formal set.
- Artifacts (gitignored under `outputs/power/`): `trace.csv`,
  `summary.md` / `summary.json`, `env.txt`, `run.log`, and the three MP4s.
- Do not quote these as system wall power. Compare only same machine,
  driver, and power mode.

## Reproduce

```bash
H3_MODEL=/home/amd/HF-MODELS/MiniMax-H3 H3_STEP_CACHE=off \
  ./tools/halo_power_trace.sh --tag 5s-dense-repro --idle-sec 30 --hz 10 -- \
  ./h3 -d "$H3_MODEL" -p "$STARSHIP" \
  --width 832 --height 480 --seconds 5 \
  --steps 50 --layers 50 --reuse 1 --seed 42 \
  -o outputs/power/5s-dense-repro.mp4
python3 tools/halo_power_summary.py outputs/power/5s-dense-repro/trace.csv
```
