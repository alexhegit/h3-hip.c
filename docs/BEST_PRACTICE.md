# Best Practice Guide

Quick reference for optimal H3 settings. All settings are environment variables.

## Quick Start

```bash
# MI300X (gfx942) — best performance + quality
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 H3_GPU_SAMPLER=1 ./h3 ...

# MI210 (gfx90a) — same settings
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 H3_GPU_SAMPLER=1 ./h3 ...

# Strix Halo (gfx1151) — same settings
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 H3_GPU_SAMPLER=1 ./h3 ...
```

**INT8 DiT is enabled by default on all ISAs.** No need to set `H3_INT8_MLP=1`.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `H3_INT8_MLP` | `1` | INT8 DiT weights (faster, lower VRAM) |
| `H3_FP8_MLP` | `0` | FP8 DiT weights (gfx942 only, experimental) |
| `H3_INT8_VAE` | `0` | INT8 Video VAE weights (−61% VAE VRAM) |
| `H3_TOKEN_REDUCTION` | `0` | Halve spatial width in middle layers (−33% denoise) |
| `H3_TOKEN_REDUCTION_SCHEDULE` | (none) | Per-step TR range schedule (see below) |
| `H3_SOL_ATTN` | `0` | Lossy sparse SDPA (`--sol-attn`); **off** = quality path |
| `H3_FBC` | `0` | First-block cache (`--fbc`); **off** = full DiT every evaluated step |
| `H3_FBC_REL` | `0.15` | Accumulated block-0 relative L2 under which later blocks are skipped |
| `H3_FBC_HEAD` / `H3_FBC_TAIL` | `2` / `2` | Leading and trailing steps that always run the full DiT |
| `H3_STEP_CACHE` | `tea` on gfx1151, `off` elsewhere | Lossy adaptive step skip (`tea`, `taylor`, or `off` for every step); `--reuse 1` plans of 12+ steps only (−15% to −22% at ~37 dB on 50-step 5 s). Validated on gfx1151 only |
| `H3_STEP_CACHE_THRESH` / `_AUDIO_THRESH` | `0.10` / `0.15` (`0.20` under 30 steps) | Clean-sample change, video / audio, under which the next step is skipped |
| `H3_STEP_CACHE_MAX_SKIPS` | `2` (`1` under 30 steps) | Skipped steps in a row |
| `H3_GPU_SAMPLER` | `0` | GPU Euler sampler (reduces latency) |
| `H3_VAE_TILE_PIXELS` | `480` | VAE tile size (256–512) |
| `H3_DISK_CACHE` | `1` | Exact disk cache of prompt embeddings and the AdaLN schedule; `0` disables |
| `H3_CACHE_DIR` | `~/.cache/h3-hip` | Disk cache directory (`$XDG_CACHE_HOME/h3-hip` when set) |
| `H3_CACHE_MAX_GIB` | `8` | Disk cache cap; least recently used entries are removed first |

## Quality Scale

All benchmarks report PSNR (peak signal-to-noise ratio) against the gold
reference (no TR, BF16 DiT, reuse=1). Use this scale to interpret values:

| PSNR | Label | What you see |
|-----:|-------|-------------|
| ≥30 dB | **gold** | Indistinguishable from reference |
| 25–30 dB | **high** | Slight quantization noise, textures intact |
| 20–25 dB | **good** | Spatial detail softens, structure intact |
| 15–20 dB | **preview** | Noticeable softness, suitable for quick review |
| <15 dB | **draft** | Composition reference only |

## Recommended Settings by Use Case

### 1. Short Video (fox-s2, ≤5 s)

**Goal**: Lowest latency

```bash
H3_INT8_VAE=1 H3_GPU_SAMPLER=1 ./h3 \
  -p "prompt" --width 512 --height 512 --frames 22 \
  --steps 2 --layers 35 --reuse 1 -o output.mp4
```

Default **fox-fast** (`./bench/fox-fast.sh`, no extra flags) on MI300X:
warm **process E2E 9.8 s**, DiT total **5.0 s**, denoise **1.94 s**.
Default **fox-s2** process E2E **10.6 s**, denoise **0.29 s**. Cold first
run ~20 s. Do not quote DiT total as time-to-MP4.
[`PERFORMANCE.md`](PERFORMANCE.md),
[`perf-runs/MI300X_2026-09-18_full.md`](perf-runs/MI300X_2026-09-18_full.md).

fox-s2 with the flags above (not the fox-fast scoreboard):

| Setting | DiT | E2E | VRAM | PSNR |
|---------|----:|----:|-----:|-----:|
| INT8 default | 3.1 s | ~8 s | ~15 GiB | 29.5 dB |
| BF16 (`H3_INT8_MLP=0`) | 6.5 s | ~16 s | ~26 GiB | 33.5 dB (gold) |

Repeated short clips skip most of the load through the disk cache (on by
default, bit-identical). On the R9700 (gfx1201) a second fox-s2 run takes
11.2 s instead of 40.3 s. A new prompt at the same steps and conditioning
still reuses the AdaLN schedule: 30.7 s. Details:
[`perf-runs/R9700_ANALYSIS_2026-11-07.md`](perf-runs/R9700_ANALYSIS_2026-11-07.md).

### 2. Long Video — Balanced (15 s cinematic)

**Goal**: Best speed/quality balance

```bash
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 H3_GPU_SAMPLER=1 ./h3 \
  -p "prompt" --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 -o output.mp4
```

| Setting | DiT | E2E | VRAM | PSNR | vs gold |
|---------|----:|----:|-----:|-----:|--------:|
| no TR (baseline) | 176 s | **213 s** | ~28 GiB | 29.5 dB | −4 dB |
| TR 4:30 (`--token-reduction`) | 111 s | **149 s** | ~28 GiB | 20.4 dB | −13 dB |
| TR schedule `50→45→30` | 79 s | ~111 s | ~32 GiB | 19.3 dB | −14 dB |

> TR 4:30 trades 13 dB for −37% denoise. Spatial detail (fur, textures) softens
> in middle blocks; temporal consistency and scene structure preserved.

### 3. Long Video — Fast (15 s cinematic)

**Goal**: Maximum speed, accept quality trade

```bash
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:4:45,20:4:30" \
  H3_INT8_VAE=1 H3_GPU_SAMPLER=1 ./h3 \
  -p "prompt" --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 --token-reduction -o output.mp4
```

Or use the preset script: `./bench/fox-15s-fast.sh`

| Setting | DiT | E2E | VRAM | PSNR | vs gold |
|---------|----:|----:|-----:|-----:|--------:|
| reuse=3 + TR 4:45 | 80 s | **118 s** | ~28 GiB | ~15 dB | −18 dB |
| reuse=3 + TR schedule | 57 s | ~85 s | ~32 GiB | ~13 dB | −20 dB |

> ~15 dB: noticeable softness across the frame, some temporal drift in fine
> details. Still recognisable; suitable for previews and rapid iteration.

**`--fbc`** is another lossy knob and does not replace `--reuse`. Use it
when the clip is many consecutive full steps (the 50-step reuse-1 5 s
fixture): gfx1151 **3478 → 698 s**, video 16.68 dB; gfx942 **167 → 53 s**,
video 16.35 dB, both better video PSNR than Sol-Attn and token reduction
on that fixture. Audio SNR is worse than Sol-Attn. On 15 s `--reuse 2`,
only 5 of 11 evaluations skip: gfx1151 **2206 s** is slower than TR
(1666 s) and Sol-Attn (1787 s); gfx942 **136 s** is only a little under
`fox-15s.sh` (146 s) and slower than `fox-15s-fast.sh` (118 s). Do not
combine with `--token-reduction`.
[`PERFORMANCE.md`](PERFORMANCE.md#first-block-cache---fbc).

**`--fasth3-lora`** is a separate opt-in path. It merges the FastH3
dense 4-step adapter at load and replaces the schedule with timesteps
999, 749, 500, 250. On MI300X the 832×480 · 5 s INT8 process is
**30.12 s** versus the 50-step dense **166.87 s**. On gfx1151 the same
shape is **350 s** (dense adapter) and **299 s** with `--taeh3`, against
a 50-step dense **3478 s**. The 864×480 · 15 s fox canvas is **1706 s**
with the full video VAE and **1436 s** with `--taeh3` (−16% E2E, decode
−92%), both at a 29.5 GiB peak. `--vsa` on gfx1151 uses the wave32 rocWMMA fine
kernel (**294 s**, **227 s** with `--taeh3`, −8.4% E2E and −76% decode
versus the per-pixel conv). `H3_VSA_MFMA=0` keeps the scalar kernel
(530 s, 478 s with `--taeh3`). The TAEH3 conv is a tiled FP32 kernel;
`H3_TAEH3_NAIVE=1` restores the per-pixel kernel. Reproduce the 15 s
row with `./bench/fox-15s-fasth3.sh` (not a scoreboard preset).
The picture is a different composition; Halo PSNR against the 50-step
clip is in
[`perf-runs/HALO_FASTH3_2026-10-09.md`](perf-runs/HALO_FASTH3_2026-10-09.md).
Download:
`./tools/download_fasth3_lora.sh`.

**`--pika-lora`** is a separate opt-in path. It merges the Pika H3 Flex
FL2VA adapter and runs six renoise steps (1000, 750, 500, 250, 100, 40).
On one MI300X the 832×480 · 5 s INT8 process is **35.0 s**, or **28.68 s**
with `--taeh3`. The 1344×768 · 5 s Prompt 1 row is **120.1 s** and
**93.5 s** with `--taeh3`. References need `--pika-ref-lora` instead of
the FL2VA file. Download and the full tables:
[`PIKA.md`](PIKA.md), `./tools/download_pika_lora.sh`.
The MI300X 5 s and 15 s tables (dense, token-reduction, `--fbc`, FastH3,
TAEH3, VSA), with the resolution, step count, and layer count of each
row, are in
[`PERFORMANCE.md`](PERFORMANCE.md#mi300x-side-by-side-5-s-and-15-s).

Optional **`--sol-attn`** is a different lossy knob (sparse SDPA, not token
pairing). Default remains dense. Do not stack with `--token-reduction`
unless you accept compounded error. Fixed-seed 15 s **no TR** E2E/SDPA
reductions are Halo **−27.3%/−42.1%**, MI210 **−18.2%/−28.9%**, and MI300X
**−10.7%/−32.5%**. On Halo, a same-seed three-way vs dense is: TR
**18.23 dB / 0.667** (audio SNR **3.11 dB**, E2E 27:46) versus Sol-Attn
**19.55 dB / 0.721** (audio SNR **10.99 dB**, E2E 29:47). TR is faster;
Sol-Attn is closer to dense; neither is a mild blur of the quality path.
Triptych:
[`fox-15s-3way-compare-gfx1151.mp4`](../assets/showcase/fox-15s-3way-compare-gfx1151.mp4).
Details: [`SOL_ATTN.md`](SOL_ATTN.md).
MI300X **1344×768 · 15 s** (not stacked): dense **947 s**, TR **612 s**
(16.9 dB), Sol-Attn **719 s** (17.7 dB). Sol-Attn on this canvas needs
the >64k-token overflow path.
[`perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md`](perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md).

### 4. Maximum Quality

**Goal**: Highest PSNR/SSIM

```bash
H3_INT8_MLP=0 ./h3 \
  -p "prompt" --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 -o output.mp4
```

| Setting | DiT | E2E | VRAM | PSNR | vs gold |
|---------|----:|----:|-----:|-----:|--------:|
| BF16 DiT | 186 s | ~219 s | ~41 GiB | 33.5 dB | gold |
| INT8 DiT (default) | 176 s | ~210 s | ~28 GiB | 29.5 dB | −4 dB |
| FP8 DiT (gfx942 only) | 179 s | ~221 s | ~31 GiB | 25.9 dB | −8 dB |

### 5. Minimum VRAM

**Goal**: Run on 16 GiB GPU

```bash
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 ./h3 ...
```

| Setting | VRAM (fox-s2) | VRAM (15 s) | PSNR |
|---------|-------------:|------------:|-----:|
| INT8 + TR + INT8 VAE | ~15 GiB | ~28 GiB | 20.4 dB |
| INT8 + TR (no INT8 VAE) | ~15 GiB | ~32 GiB | 20.4 dB |

## ISA-Specific Notes

### MI300X (gfx942)

- **FP8 available** (`H3_FP8_MLP=1`): 6% faster than INT8 for long video, but −8 dB PSNR (25.9 vs 29.5 dB)
- **INT8 recommended** for most use cases: best balance of speed, quality, and VRAM
- **GPU sampler recommended**: reduces latency for short video

### MI210 (gfx90a)

- **INT8 recommended** (default): same speed as BF16, 32% less VRAM
- **FP8 not available**: falls back to INT8 with warning
- **GPU sampler recommended**: reduces latency

### Strix Halo (gfx1151)

- **INT8 recommended** (default): 64% faster than BF16 for short video
- **FP8 not available**: falls back to INT8 with warning
- **GPU sampler NOT recommended**: no benefit on RDNA
- **I/O bound**: E2E dominated by weight loading (~107 GiB)
- **Step cache on by default** for `--reuse 1` plans of 12+ steps (see
  [Adaptive Step Cache](#adaptive-step-cache-h3_step_cache));
  `H3_STEP_CACHE=off` for every-step dense

## Token Reduction Schedule

`H3_TOKEN_REDUCTION_SCHEDULE` provides per-step control over which DiT blocks
use token reduction. Works independently of `--token-reduction` — setting the
env var auto-enables TR.

**Format:** `STEP:BEGIN:END,STEP:BEGIN:END,...`
- `STEP` — denoising step to apply from (0-indexed)
- `BEGIN:END` — TR block range (e.g., `4:30` = blocks 4–29)
- Later entries override earlier ones
- `STEP:0:0` disables TR from that step onward

**Examples:**

```bash
# Fixed TR blocks 4–29 for all steps (auto-enables TR)
H3_TOKEN_REDUCTION_SCHEDULE="0:4:30" ./h3 ...

# Aggressive early, conservative late
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:4:45,20:4:30" ./h3 ...

# Same knobs as fox-15s.sh + default schedule (on-demand; not the default scoreboard)
./bench/fox-15s-sched.sh /path/to/MiniMax-H3

# TR for first 10 steps, then full quality
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:0:0" ./h3 ...

# Combine with --token-reduction for maximum speed
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:4:45,20:4:30" \
  ./h3 --token-reduction ...
```

### Benchmark data (MI300X / gfx942)

**5 s video** (864×480, 20 steps, 45 layers, reuse=2):

| Config | DiT | PSNR | vs gold | Label |
|--------|----:|-----:|--------:|-------|
| no TR | 30.5 s | 29.5 dB | −4 dB | high |
| TR 4:30 | 20.4 s | 20.4 dB | −13 dB | good |
| Schedule `50→45→30` | 15.4 s | 19.3 dB | −14 dB | preview |
| Schedule `4:50` full | 14.3 s | lower | — | draft |
| Schedule `4:50→disable` | 23.2 s | 19.0 dB | −14 dB | preview |

**15 s cinematic** (864×480, 20 steps, 45 layers, reuse=2), MI300X
2026-09-18 process E2E:

| Config | Denoise | Process E2E | PSNR | vs gold | Label |
|--------|--------:|------------:|-----:|--------:|-------|
| no TR | 175.5 s | **213 s** | 29.5 dB | −4 dB | high |
| TR 4:30 | 111.0 s | **149 s** | ~20 dB | −13 dB | good |
| reuse=3 + TR (`fox-15s-fast.sh`) | 80.1 s | **118 s** | ~15 dB | −18 dB | preview |

## Adaptive Step Cache (`H3_STEP_CACHE`)

After each evaluated step the sampler checks how far its estimate of the
final clean frame moved since the last evaluation, for video and audio
separately. When both barely moved, it skips the next DiT pass and reuses
that estimate. The first 24% and last 20% of the steps always run in full.

**On by default on gfx1151** (`tea`, with a notice at the start of the run).
`H3_STEP_CACHE=off` runs every step; off by default on every other GPU.
Numbers below are gfx1151, against every-step dense of the same plan.

**Strengths**

- Speed at almost no visible cost on 50-step plans: 832×480 · 5 s is 14%
  faster and 1344×768 · 5 s 22% faster, both about 37 dB (gold:
  indistinguishable from the reference). The higher the resolution, the more
  each skipped step saves.
- Fills the gap between dense and the lossy speedups, which sit at 20 dB or
  below. `H3_STEP_CACHE_THRESH=0.20 H3_STEP_CACHE_AUDIO_THRESH=0.20` goes to
  25% faster at 32.6 dB.
- Stacks with `--token-reduction`: another 18% off TR with almost no further
  change to the picture.
- Decides per run from what the clip is doing, with a separate audio check
  (mid-run, audio often keeps moving after the picture has settled).
- Safe to leave on: threshold 0 is bit-identical to dense, output is
  deterministic, no extra weights, and other GPUs and the fast paths are
  untouched.

**Limits**

- Bounded gain: with the dense head and tail and at most two skips in a row,
  a 50-step plan can skip at most 19 steps, about 1.6× on denoise in theory.
  `--reuse 2` (44% faster) and FastH3 / VSA (9–14× at 1344×768) go much
  further, at a real quality cost.
- Only `--reuse 1` plans of 12+ steps. The 15 s presets (`--reuse 2`) and the
  4–6 step FastH3 / VSA / Pika schedules run unchanged. The bare CLI default
  (20 steps, short clip) skips about one step: ~5% off denoise.
- Short plans gain less: a 20-step 15 s plan with `--reuse 1` is 9% faster
  (37.8 dB) and its audio drifts more (log-spectral distance 5.2 dB against
  3.7–4.5 dB at 50 steps).
- At the `--reuse 2` budget (26 of 50 evaluations) it is slightly better on
  video but worse on audio, so use `--reuse 2` there.
- CPU Euler sampler only (an explicit `H3_STEP_CACHE` with
  `H3_GPU_SAMPLER=1` uses the CPU sampler). Validated on gfx1151 only, with
  thresholds calibrated on a few prompts.
- On gfx1151 the default output is no longer every-step dense: set
  `H3_STEP_CACHE=off` for dense reference runs (`tools/halo_matrix.sh` does).

**Use it** for 50-step, high-resolution, quality-first renders. **Turn it
off** for dense references; for large speedups use `--reuse 2`,
`--token-reduction` or FastH3. Results:
[`perf-runs/HALO_TELA_2026-12-14.md`](perf-runs/HALO_TELA_2026-12-14.md).

## Trade-off Summary

| Setting | Speed | Quality (PSNR) | Label | VRAM |
|---------|-------|---------------:|-------|------|
| BF16 DiT | Slowest | 33.5 dB | gold | High |
| INT8 DiT (default) | Fast | 29.5 dB | high | Low |
| FP8 DiT (gfx942) | Fastest | 25.9 dB | high | Low |
| TR 4:30 | −33% | 20.4 dB | good | Lower |
| TR schedule 50→45→30 | −50% | 19.3 dB | preview | Lower |
| reuse=3 + TR 4:45 | −65% | ~15 dB | preview | Lower |
| INT8 VAE | Same | Same | — | −61% VAE |
| GPU Sampler | Lower latency | Same | — | Same |
| Step cache `tea` (gfx1151 default, 50 steps) | −14% to −22% | ~37 dB vs every-step dense | gold | Same |

## Performance Tuning

### Monitor Performance

```bash
# Print per-phase GPU timing
H3_PROFILE=1 ./h3 ...

# Check VRAM usage
rocm-smi -d vim
```

### Common Issues

1. **OOM on 16 GiB GPU**: Enable `H3_INT8_VAE=1` and `H3_TOKEN_REDUCTION=1`
2. **Slow short video**: Enable `H3_GPU_SAMPLER=1`
3. **Low quality**: Disable INT8 (`H3_INT8_MLP=0`) for BF16 (+4 dB)
4. **FP8 not working**: Only available on MI300X (gfx942)

## Examples

### Fox-s2 (Short Video)

```bash
# Default (INT8, fast, 29.5 dB)
./h3 -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 \
  --steps 2 --layers 35 --reuse 1 -o fox.mp4

# BF16 (high quality, 33.5 dB)
H3_INT8_MLP=0 ./h3 -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 \
  --steps 2 --layers 35 --reuse 1 -o fox-hq.mp4
```

### 15 s Cinematic (Long Video)

```bash
# Balanced (INT8 + TR, 20.4 dB, ~145s)
H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 H3_GPU_SAMPLER=1 \
  ./h3 -p "A cinematic shot of a fox in the forest." \
  --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 -o fox-15s.mp4

# Fast (TR schedule, ~19 dB, ~111s)
H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:4:45,20:4:30" \
  H3_INT8_VAE=1 H3_GPU_SAMPLER=1 \
  ./h3 -p "A cinematic shot of a fox in the forest." \
  --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 --token-reduction -o fox-15s-fast.mp4

# Maximum quality (BF16, 33.5 dB, ~219s)
H3_INT8_MLP=0 ./h3 -p "A cinematic shot of a fox in the forest." \
  --width 864 --height 480 --frames 362 \
  --steps 20 --layers 45 --reuse 2 -o fox-15s-hq.mp4
```
