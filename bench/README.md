# Benchmarks

Standardized E2E benchmarks for cross-GPU and cross-version comparison.
All scripts use `--profile` and print per-phase GPU timing.

## Presets

| Script | Resolution | Frames | Steps | Layers | Reuse | Quality | Use case |
|--------|-----------|--------|-------|--------|-------|---------|----------|
| `fox-s2.sh` | 512×512 | 22 | 2 | 35 | 1 | Lossless | HIP A/B (MI300X warm process E2E **10.6 s**) |
| `fox-fast.sh` | 512×512 | 22 | 20 | 45 | 2 | Lossless | Standard short clip (MI300X warm process E2E **9.8 s**; DiT total 5.0 s) |
| `fox-15s.sh` | 864×480 | 362 | 20 | 45 | 2 | **~18 dB vs no-TR** (Halo) | Long cinematic; TR 4:30; MI300X process E2E **149 s** |
| `fox-15s-fast.sh` | 864×480 | 362 | 20 | 45 | 3 | **~15 dB** | Fast long cinematic; MI300X process E2E **118 s** |

Default scoreboard is the four scripts above (plus a hand-run 15 s **without**
TR). Do **not** include schedule in automated / default retunes.

## On-demand: TR schedule

`fox-15s-sched.sh` is **opt-in**. Same 15 s knobs as `fox-15s.sh` (reuse=2)
with `H3_TOKEN_REDUCTION_SCHEDULE` (default `0:4:50,10:4:45,20:4:30`).
Visible quality trade vs TR 4:30; not the tagged quality path. v0.12.0 has
no Halo / MI210 / current-`main` MI300X numbers yet
([issue #4](https://github.com/alexhegit/h3-hip.c/issues/4)).

```bash
./bench/fox-15s-sched.sh /path/to/MiniMax-H3

# Override the schedule string
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:0:0" ./bench/fox-15s-sched.sh
```

A wider reuse=3 sweep lives in `tools/tr_sweep.sh` (not a scoreboard script).

## On-demand: FastH3

`fox-15s-fasth3.sh` is **opt-in** and not part of the scoreboard above.
It is the 864×480 fox prompt with the dense 4-step adapter and `--taeh3`.
FastH3 forces 4 steps, 50 layers, and `--reuse 1`, and rejects token
reduction. gfx1151 process E2E is **1435.79 s** (TAEH3 decode 19.475 s)
against **1706.16 s** with the full video VAE.
[`docs/perf-runs/HALO_FASTH3_2026-10-09.md`](../docs/perf-runs/HALO_FASTH3_2026-10-09.md).

```bash
./bench/fox-15s-fasth3.sh /path/to/MiniMax-H3
```

## Usage

```bash
# Default model path
./bench/fox-fast.sh

# Custom model path
./bench/fox-fast.sh /path/to/MiniMax-H3

# Fast 15s (reuse=3, TR 4:45, quality trade)
./bench/fox-15s-fast.sh

# TR 4:30 15s (reuse=2; lossy vs no-TR — see docs/SOL_ATTN.md)
./bench/fox-15s.sh

# Root-level wrappers still work
./fox-fast.sh
```

## Environment knobs

| Variable | Default | Effect |
|----------|---------|--------|
| `H3_MODEL` | `/mnt/doscratch/MiniMax-H3` | Model checkpoint path |
| `H3_TOKEN_REDUCTION` | 0 | Enable token reduction (TR) |
| `H3_TOKEN_REDUCTION_BLOCKS` | 4:30 | TR block range BEGIN:END |
| `H3_TOKEN_REDUCTION_EARLY` | 10:40 | Early steps wider range (STEPS:END) |
| `H3_TOKEN_REDUCTION_SCHEDULE` | (none) | Per-step `STEP:BEGIN:END,...` (set by `fox-15s-sched.sh`) |
| `H3_INT8_VAE` | 0 | INT8 Video VAE weights (−64% VRAM, −9% wall) |
| `H3_GPU_SAMPLER` | 0 | GPU Euler sampler |
| `H3_PROFILE` | 0 | Enable profiling (always on via --profile) |

## Strix Halo (gfx1151) — `main` 2026-12-12 (v0.21.0)

Same box as below, 96 GiB VRAM carveout. Logs and the full 5 s / 15 s MI300X
matrix replay (`tools/halo_matrix.sh`):
[`docs/perf-runs/HALO_2026-12-12.md`](../docs/perf-runs/HALO_2026-12-12.md).

| Script | DiT denoise | Process E2E | vs 2026-09-12 denoise |
|--------|----------:|------------:|-----------------------|
| `fox-s2.sh` | **3.6–3.7 s** | 72.3 s | 3.81 s |
| `fox-fast.sh` | **24.5 s** | 82.5 s | 26.4 s |
| no TR 15 s | **1805 s** | **2077.5 s** | 2167 s |
| `fox-15s.sh` | **1151 s** | **1412.0 s** | 1373 s |
| `fox-15s-fast.sh` | **826 s** | **1100.5 s** | 988 s |

The 2026-09-12 rows predate the 2026-09-15 AdaLN fix (fox-s2 md5
`19364c32…` → `26ab2980…`), so their output bytes differ from today's. The
other md5s are in the ledger.

## Strix Halo (gfx1151) — `main` 2026-09-12

AMD Ryzen AI MAX+ 395 / Radeon 8060S. Logs under
[`docs/perf-runs/HALO_2026-09-12.md`](../docs/perf-runs/HALO_2026-09-12.md).

| Script | DiT denoise | E2E (phase sum) | vs v0.11.0 Halo denoise |
|--------|----------:|----------------:|------------------------|
| `fox-s2.sh` | **3.81 s** | I/O | 3.36 s → +13% |
| `fox-fast.sh` | **26.4 s** | I/O | 24.5 s → +8% |
| no TR 15 s | **2167 s** | **40 min 4 s** | 2198 s → −1.4% |
| `fox-15s.sh` | **1373 s** | **26 min 56 s** | no-TR 2167 s → **−37%** |
| `fox-15s-fast.sh` | **988 s** | **20 min 44 s** | reuse=3 |

Do not use `--token-reduction` on fox-s2 / fox-fast (same as MI300X). GPU
sampler is not a Halo win.

## MI210 (gfx90a) — `main` 2026-09-12

Four-GPU MI210 box, 64 GiB/card. Logs under
[`docs/perf-runs/MI210_2026-09-12.md`](../docs/perf-runs/MI210_2026-09-12.md).
Default DiT is INT8.

| Script | DiT denoise | E2E | vs 2026-09-02 INT8 denoise |
|--------|----------:|----:|---------------------------:|
| `fox-s2.sh` | **1.38 s** | **11.16 s** | 1.33 s → +4% |
| `fox-fast.sh` | **9.04 s** | **19.50 s** | 9.11 s → −1% |
| no TR 15 s | **647 s** | **12 min 12 s** | 660 s → −2% |
| `fox-15s.sh` | **408 s** | **8 min 13 s** | no-TR 647 s → **−37%** |
| `fox-15s-fast.sh` | **294 s** | **6 min 18 s** | reuse=3 |

Do not use `--token-reduction` on fox-s2 / fox-fast.

## MI300X (gfx942) — `main` 2026-09-12

MI300X VF, 192 GiB. Logs under
[`docs/perf-runs/MI300X_2026-09-12.md`](../docs/perf-runs/MI300X_2026-09-12.md).
Default DiT is INT8.

2026-09-12 columns below are **DiT total**. 2026-09-18 **process E2E**
(tag v0.12.0 `b0ff702`):
[`docs/perf-runs/MI300X_2026-09-18_full.md`](../docs/perf-runs/MI300X_2026-09-18_full.md).

| Script | Denoise | DiT total (2026-09-12) | Process E2E (2026-09-18) |
|--------|----------:|-----------------------:|-------------------------:|
| `fox-s2.sh` | **0.29 s** | **3.27 s** | **10.6 s** |
| `fox-fast.sh` | **1.94 s** | **5.21 s** | **9.8 s** |
| no TR 15 s | **176 s** | **179.5 s** | **213 s** |
| `fox-15s.sh` | **111 s** | **114.7 s** | **149 s** |
| `fox-15s-fast.sh` | **80 s** | **83.1 s** | **118 s** |

Do not use `--token-reduction` on fox-s2 / fox-fast.
