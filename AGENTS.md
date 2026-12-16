# AGENTS.md — h3-hip.c

HIP port of antirez/h3.c for AMD GPUs. One tree, five ISAs.

## Build

`HIP_ARCH` is **required** on every build (except `make clean`). The Makefile will error without it.

```bash
make HIP_ARCH=gfx1100 -j$(nproc) h3   # Radeon Pro W7900 (RDNA3, wave32)
make HIP_ARCH=gfx1151 -j$(nproc) h3   # Strix Halo (RDNA3.5, wave32)
make HIP_ARCH=gfx1201 -j$(nproc) h3   # Radeon AI PRO R9700 (RDNA4, wave32)
make HIP_ARCH=gfx90a  -j$(nproc) h3   # MI210 / MI250X (CDNA2)
make HIP_ARCH=gfx942  -j$(nproc) h3   # MI300X (CDNA3)
make clean                              # no HIP_ARCH needed
```

`gfx1200` uses the same wave32 path as `gfx1201`. There is no `/opt/rocm` on a TheRock wheel install: put that runtime's `bin` on `PATH` so `hipcc` and `hipconfig` resolve, or pass `ROCM_PATH` as the `_rocm_sdk_devel` prefix.

After changing arch, always `make clean` before rebuilding.

## Test commands

```bash
# Full unit + smoke suite (requires model weights for some sub-tests)
make HIP_ARCH=gfx1100 -j$(nproc) test    # W7900
make HIP_ARCH=gfx1151 -j$(nproc) test    # Strix Halo
make HIP_ARCH=gfx90a  -j$(nproc) test    # MI210
make HIP_ARCH=gfx942  -j$(nproc) test    # MI300X

# Functional encoders only (needs $H3_MODEL)
make HIP_ARCH=gfx942 hip-functional

# Fox-s2 md5 regression gate (Halo only)
make HIP_ARCH=gfx1151 halo-regression
# or: ./tools/halo_regression.sh [--clean] [--skip-e2e] [--strict]

# --serve vs CLI fox-s2 md5 gate (any ISA; port 8597, about 100 s)
make HIP_ARCH=gfx1201 serve-regression

# gfx1151 replay of the MI300X 5 s / 15 s matrix (hours; one case at a time)
H3_MODEL=... ./tools/halo_matrix.sh --list          # case order
H3_MODEL=... ./tools/halo_matrix.sh --only 5s-fbc   # one case
./tools/halo_matrix_summary.py TAG                  # Markdown table from the logs
```

Set `H3_MODEL=/path/to/MiniMax-H3` if weights are not at the Makefile default (`/home/amd/HF-MODELS/MiniMax-H3`).

`hip-test` skips tokenizer and av-mux sub-tests if weights/FFmpeg are missing (prints "skip:" lines). `hip-functional` requires `H3_MODEL` for all sub-tests.

## Architecture

- **Entry point:** `main.c` → `h3_cli.c` → `h3.c` (public API in `h3.h`)
- **HIP backend:** `backends/h3_gpu_hip.c` (host-side GPU calls), `kernels/h3_kernels.hip` + `kernels/h3_kernels_extra.hip` (device kernels)
- **Metal sources** (`h3_gpu.m`, `h3_shaders.metal`, `h3_metal.m`) are reference-only for upstream parity — not compiled on Linux
- **Major pipelines:** DiT (`h3_dit.c`, `h3_dit_schedule.c`), Video VAE (`h3_video_vae.c`), Audio VAE (`h3_audio_vae.c`), Text encoder (`h3_text_encoder.c`), Vision encoder (`h3_vision_encoder.c`), FFmpeg mux (`h3_ffmpeg.c`)
- **HTTP daemon (experimental):** `./h3 -d MODEL --serve` → `h3d.c` (loopback JSON+SSE, protocol **v1alpha**). Bind `127.0.0.1:8571` unless `H3D_BIND`/`H3D_PORT` are set. Do not expose the daemon on a public interface. Contract: [`docs/DESIGN_DHS.md`](docs/DESIGN_DHS.md). Agent plugin lives in a separate repo (`dsh-plugin-h3-hip`).
- **ComfyUI node (experimental):** `integrations/comfyui/` (V3 node API, symlink into `custom_nodes/`), a thin client of `--serve`; `run_workflow.py` queues the API-format graphs in `workflows/` headless. User guide: [`docs/wiki/ComfyUI.md`](docs/wiki/ComfyUI.md).
- **Wave mode:** gfx1100, gfx1151 and gfx1201 use wave32 (rocWMMA; gfx12 accumulator rows differ, see `H3_WMMA_ACC_ROW`); gfx90a/gfx942 use wave64 (MFMA). Kernel selection is compile-time via `HIP_ARCH`.

## Key gotchas

- `H3_HIP_DEVICE=N` or `HIP_VISIBLE_DEVICES=N` selects GPU on multi-GPU boxes. Do not run two weight-streaming T2VA jobs simultaneously.
- W7900 (gfx1100, 45 GiB usable): 1344×768 · 15 s dense is 3780 s with a warm disk cache and `H3_DISK_CACHE_DIT_INT8=1`, peak 38.5 GiB, md5 `63d83276…`. The test box needs `HIP_VISIBLE_DEVICES=0` (iGPU present), `H3_FFMPEG=/usr/bin/ffmpeg`, and the `../rocWMMA` / `../rocm-7.14-dev` header trees (no ROCm dev packages). Weight pread goes serial on rotational disks (`H3_PREAD_THREADS` overrides). gfx110x defaults to a gfx11 S^T/O^T SDPA (SDPA −13.5% at 109k tokens). It is not bit-identical to the PF kernel, because gfx11 WMMA rounds differently with swapped operands. `H3_SDPA_WMMA_T=0` restores PF (4217 s, md5 `48ab9821…`), and gfx1151 keeps PF (timed 2026-12-12 with `--fbc`: `H3_SDPA_WMMA_T=1` is −4% SDPA at 5 s and −6% at 15 s, not bit-identical, so it stays opt-in). Lossy on the W7900: `--fbc` ~2220 s at 19.1 dB, `--sol-attn` ~2800 s at 18.0 dB, `--fasth3-lora` ~1850 s at 14.5 dB, all warm estimates. See `docs/perf-runs/W7900_MAIN_PORT_2026-11-15.md`.
- gfx1151 (Strix Halo, 96 GiB carveout / 31 GiB host): fox-s2 md5 is `26ab2980…` (the old `1731f95c…` is v0.9.0). 2026-12-12 v0.21.0 matrix, all md5s reproduce earlier ledgers: 832×480 · 5 s dense 1760.7 s, `--fbc` 442.8 s, VSA + TAEH3 177.4 s; 864×480 · 15 s dense 2077.5 s, FastH3 987.1 s, VSA + TAEH3 594.8 s; Pika 5 s 322.6 s, 15 s 1360.2 s. `hip-functional` needs `Ref2VA/` on disk; with it present the ref2va smoke passes (47.5 s on 2026-12-13). See `docs/perf-runs/HALO_2026-12-12.md`.
- Multi-task parallelism is **not supported** on a single GPU (shared kernel state). Use `HIP_VISIBLE_DEVICES` for multi-process isolation. See `docs/DESIGN_MULTI_TASK.md`.
- `H3_INT8_MLP=1` enables INT8 DiT on all ISAs (default is INT8 on all platforms). Set `H3_INT8_MLP=0` to use BF16.
- `H3_INT8_HOST=1` keeps those INT8 linears in host RAM and copies one block to the GPU at a time. Same numbers as resident INT8. This is how 1344×768 fits in 32 GiB. It does not combine with `--ssd-streaming`. The parked weights sit in one pinned arena and two device slots alternate, so block N+1 copies on a second stream while block N runs (+1 slot, ~0.37 GiB). `H3_INT8_HOST_OVERLAP=0`, or a failed pinned allocation, falls back to one slot refilled after each block.
- On RDNA (WMMA F32 path) the video VAE stores its block linear weights as BF16 at load, the same rounding the kernel applied per call: same output, VAE peak ~9.4 → ~5.1 GiB. `H3_F32_BF16_WEIGHT=0` keeps F32 weights. On gfx120x that linear runs a 256×128 tile with BK=64 (`H3_F32_WMMA_CFG=6`, `H3_F32_WMMA_PIPE=2`): same bits, VAE linear −25%. gfx1151 keeps cfg 3 / BK=32. `make h3_bench_vae_linear` times every tile and pipeline and checks each one bitwise.
- Device tensors that do not fit under `H3_DEVICE_WEIGHT_RESERVE_GIB` (20 GiB on ≥48 GiB cards, 4 GiB below that) silently fall back to pinned host memory, and kernels then read them over PCIe. On a 32 GiB card that made the 15 s video VAE ~20× slower. `H3_HIP_MEMLOG=1` prints every fallback and the free VRAM at each context.
- `H3_FP8_MLP=1` enables FP8 DiT on gfx942 only (experimental, uses hipBLASLt). FP8 supersedes INT8 when set.
- `H3_FP8_CLIP=0.95` (default) weight quantization clip factor. Lower values improve PSNR (+1.2 dB at 0.95 vs 1.0).
- `H3_INT8_VAE=1` enables INT8 Video VAE weights (69% VRAM reduction, ~9% slower).
- `H3_GPU_SAMPLER=1` keeps latents on GPU during Euler denoise (large fox-s2
  win on MI300X; **not** a gfx1151 short-clip win in the 2026-09-03 retune).
- `H3_TOKEN_REDUCTION=1` halves spatial width in middle DiT blocks (~37% faster
  long video). Same as `--token-reduction`.
- `--fbc` / `H3_FBC=1` is **lossy** first-block cache (off by default). It
  always runs block 0 and skips the rest of the step when the accumulated
  relative L2 stays under `H3_FBC_REL` (default 0.15). Head/tail steps
  (`H3_FBC_HEAD` / `H3_FBC_TAIL`, default 2) stay dense. It does not
  replace `--reuse`. Do not combine with `--token-reduction`, core reuse
  above 1, or `--ssd-streaming`. Strongest on 50-step reuse-1 clips;
  small on 15 s `--reuse 2`. See `docs/PERFORMANCE.md`.
- `H3_STEP_CACHE=tea|taylor` is **lossy** adaptive step skipping. **On by
 default on gfx1151 only** (`tea`, prints a notice; `H3_STEP_CACHE=off` runs
 every step); off by default on gfx90a, gfx942, gfx1100 and gfx120x, where
 an explicit `tea` works but is not validated. CPU Euler sampler; only
 `--reuse 1` plans of 12+ steps (the bare CLI default is one: 20 steps,
 reuse 1). Other runs, and a default-on run with `H3_GPU_SAMPLER=1`, run
 unchanged. `tools/halo_matrix.sh` pins `H3_STEP_CACHE=off` so its dense
 rows stay dense. A step is
 skipped when the clean-sample estimate moved less than
 `H3_STEP_CACHE_THRESH` (0.10) for video and `H3_STEP_CACHE_AUDIO_THRESH`
 (0.15) for audio since the last evaluation; the first 24% and last 20% of
 steps stay dense, at most 2 skips in a row. gfx1151 832×480 · 5 s: −15%
 E2E at 37.6 dB with the defaults, −25% at 32.6 dB with 0.20/0.20, −18% on
 top of `--token-reduction` at almost no further change; 1344×768 · 5 s:
 −22% (7951 → 6197 s) at 37.2 dB. Under 30 steps each step moves audio
 about twice as far, so the defaults become audio 0.20 and one skip in a
 row: 864×480 · 15 s, 20 steps, `--reuse 1` is −9% (3552 → 3232 s) at
 37.8 dB, audio LSD 5.17 (the 50-step bounds skip nothing there). At the
 `--reuse 2` budget it is +0.8 dB video but worse audio, so `--reuse 2`
 stays the pick there. Threshold 0 is bit-identical to dense. See
 `docs/perf-runs/HALO_TELA_2026-12-14.md`.
- Every generation prints `h3 perf: device-alloc=… host-fallback=…
 disk-cache hit=… miss=…` and an `h3 perf warn:` line when a device tensor
 fell back to pinned host memory. `make check-kernels` gates register spills
 and scratch against `tools/kernel_baseline.json` (gfx1151 baseline only;
 run `tools/check_kernels.py --write-baseline kernels/*.o` on a known-good
 build for another ISA). `tools/av_compare.py REF.mp4 OUT.mp4…` prints video
 PSNR / SSIM and audio log-spectral distance.
- On gfx12 the dense SDPA is an S^T/O^T WMMA kernel (P never touches LDS; bit-identical, about -20% SDPA). `H3_SDPA_WMMA_T=0` restores the previous kernel. `H3_SDPA_DUMP` + `make h3_sdpa_bench` time SDPA variants offline on captured inputs; see `docs/perf-runs/R9700_ANALYSIS_2026-11-07.md`.
- `--sol-attn` / `H3_SOL_ATTN=1` is **lossy** long SDPA (off by default).
  Measured on gfx1151, gfx90a, and gfx942. gfx1151 uses a separate wave32
  rocWMMA sparse kernel. Do not stack with `--token-reduction` by default.
  ≤1024 KV tiles (64k tokens) keep the static LDS route tables; longer
  sequences (1344×768 · 15 s is 109k tokens) use dynamic-shared 8/32.
  Halo 15 s three-way (dense / TR / Sol-Attn): `docs/SOL_ATTN.md` and
  `assets/showcase/fox-15s-3way-compare-gfx1151.mp4`.
- `H3_TOKEN_REDUCTION_SCHEDULE` is per-step TR (`STEP:BEGIN:END,...`); setting
  it enables TR. On-demand bench only: `./bench/fox-15s-sched.sh` — not part of
  the default `bench/` scoreboard. See [issue #4](https://github.com/alexhegit/h3-hip.c/issues/4).
- `--profile` sets `H3_PROFILE=1` and prints per-phase GPU timing with op-class breakdown.
- `--show` live preview requires Kitty/Ghostty/WezTerm/Konsole; override with `H3_TERMINAL=kitty`.
- `--pika-lora` / `--pika-ref-lora` merge a Pika H3 Flex rank-128 LoRA and force the 6-step renoise schedule (1000, 750, 500, 250, 100, 40), 50 layers, and `--reuse 1`. `--pika-lora` is FL2VA; references need `--pika-ref-lora`. Do not combine with `--fasth3-lora`, token reduction, sol-attn, fbc, VSA, SSD streaming, or core reuse above 1. `--pika-lora` sets `H3_GPU_SAMPLER=1` unless that variable or `H3_CPU_SAMPLER` is already set. Download: `./tools/download_pika_lora.sh`. See `docs/PIKA.md`.
- `--serve` is experimental. Clients must send `X-H3-Protocol: v1alpha`. `-d` / `H3D_MODEL_PATH` select weights; `H3D_MODEL_PATH_FL2VA` and `H3D_MODEL_PATH_REF2VA` override per mode. Outputs go to `H3D_OUTPUT_ROOT` (default `~/.h3d/outputs`). `--serve` has no Pika flag. On a discrete card below 48 GiB `--serve` sets `H3_INT8_HOST=1` itself so the cached DiT leaves room for the video VAE (`docs/KNOWN_ISSUES.md` KI-007); an explicit `H3_INT8_HOST` wins. The daemon keeps its generation cache (9.5 GiB VRAM + 19 GiB RAM after an 864×480 FastH3 job on the R9700) until `POST /v1/cache/release`, a job with `options.release_after`, or `H3D_IDLE_RELEASE_SEC` frees it; output is unchanged (`DESIGN_DHS.md` §13.7). `options.fasth3: true` uses the daemon's own dense FastH3 adapter (`H3D_FASTH3_LORA`, default the `download_fasth3_lora.sh` location; `/v1/info` `adapters.fasth3`). `./tools/h3d_smoke.py` checks a running daemon (validation, concurrency, cancel, SSE, cache release); `--generate --fox-md5 MD5` adds fox-s2 on a cache miss and a cache hit. `make serve-regression` runs it against the same build's CLI (KI-005).
- A disk cache (`h3_disk_cache.c`, on by default) stores two exact results: the text-only T2VA prompt embedding (per token ids) and the AdaLN schedule (per sigma schedule and conditioning). A hit skips the 47 GiB text encoder and the 26 GiB AdaLN weight read. fox-s2 on the R9700 goes from 40.3 s to 11.2 s with the same md5. Keys hold the executable, the HIP/hipBLAS libraries, the weight shards, the FastH3/Pika adapter file, and every `H3_*` variable except reporting ones and the DiT-forward families `H3_FBC*`, `H3_SOL_ATTN*` and `H3_TOKEN_REDUCTION*` (none of the cached results depends on them, so `--fbc` / `--sol-attn` / `--token-reduction` still hit). A rebuild or any other new switch is a miss, never a stale hit. `H3_DISK_CACHE=0` disables it, `H3_CACHE_DIR` moves it (default `~/.cache/h3-hip`), `H3_CACHE_MAX_GIB` caps it (default 8, LRU). `H3_DISK_CACHE_DIT_INT8=1` also stores the quantized INT8 DiT core (~385 MB per block, ~17 GiB for 45 layers; raise `H3_CACHE_MAX_GIB`), skipping the BF16 core read and quantize with the same bits.
- Weight loading is ~107 GiB on the T2VA path. First run is slow; page-cache miss is expected on low-RAM boxes.
- `linenoise.o` is vendored and compiled with relaxed warnings (`-Wno-conversion`).

## Model weights

Official checkpoint: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). Expected at `./MiniMax-H3/` or set `H3_MODEL`. Partial download: `./tools/download_weights.sh` (`FL2VA/` ~134 GiB for T2VA; `--both` adds `Ref2VA/`). Root `transformer/`, `transformer_ref/`, `text_encoder/`, and `vae/` are unused. The optional 4-step dense LoRA is `./tools/download_fasth3_lora.sh` (`dense-datafree/adapter_model.safetensors`, ~1.4 GiB) and is passed with `--fasth3-lora`. The optional Pika H3 Flex LoRAs are `./tools/download_pika_lora.sh` (`fl2va/adapter.safetensors`, ~2.77 GB; `--both` adds Ref2VA) and are passed with `--pika-lora` / `--pika-ref-lora`. Do not download that repo's base-weight copy. `--vsa` needs the same script's `--vsa` adapter (`vsa-datafree/adapter_model.safetensors`). `--taeh3` takes `./tools/download_taeh3.sh`. All three stay off by default and are not part of the `bench/` scoreboard. MI300X 5 s / 15 s numbers: `docs/perf-runs/MI300X_COMPARE_2026-10-07.md`. The 768p Prompt 1 comparison is `docs/perf-runs/MI300X_VS_NVIDIA_768P_2026-10-07.md`. gfx1151 FastH3 / TAEH3 / VSA, including the wave32 rocWMMA fine kernel and the tiled TAEH3 conv (5 s VSA+TAEH3 226.69 s), is `docs/perf-runs/HALO_FASTH3_2026-10-09.md`.

## Documentation

- `docs/BEST_PRACTICE.md` — quick reference for optimal settings
- `docs/PERFORMANCE.md` — scoreboard; MI300X process E2E vs DiT total
- `docs/perf-runs/R9700_COMFYUI_COMPARE_2026-11-09.md` — R9700 vs ComfyUI native MiniMax-H3 (method, medians, caveats, quotable claim)
- `docs/perf-runs/MI300X_2026-09-18_full.md` — 2026-09-18 MI300X retake
- `docs/PIKA.md` — opt-in Pika H3 Flex (download, commands, MI300X speed, quality)
- `docs/SOL_ATTN.md` — opt-in lossy Sol-Attn (speed vs quality vs dense)
- `docs/KNOWN_ISSUES.md` — tracked gaps (CPU Euler sampler, nearest-neighbor host scale, etc.)
- `docs/DESIGN_MULTI_TASK.md` — multi-task parallelism design options
- `docs/DESIGN_DHS.md` — `--serve` daemon protocol v1alpha and DSH plugin phases
- `docs/DESIGN_SERVE_CLIENTS.md` — plan/tracker: ComfyUI through `--serve` (daemon gate + idle VRAM release, in-tree node, wiki tutorial, public release)
- `docs/wiki/` — Getting started, T2VA pipeline, Long video, ComfyUI
