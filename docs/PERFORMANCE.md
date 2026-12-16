# Performance

Headline numbers. Timed SKUs: **Strix Halo (gfx1151)**, **MI210 (gfx90a)**,
**MI300X (gfx942)**, **Radeon AI PRO R9700 (gfx1201)**. Build with an explicit `HIP_ARCH`
([Getting started](wiki/Getting-started.md)). MI250 / MI250X share `gfx90a`
with MI210 but are not these numbers. Wall time moves with page-cache state. **Process E2E** is
`/usr/bin/time` until `h3: wrote` the muxed MP4. **DiT total** is
`--profile` `H3 DiT total` (load + Euler). **Denoise** is
`H3 DiT Euler denoise`. On short MI300X clips those three are different
numbers: text encoder, VAEs, and mux sit outside DiT total. Peak VRAM is
the high-water mark across the entire pipeline.

Engineering logs (phase tables, rejected experiments) live under
[`perf/`](perf/README.md) and [`perf-mi210/`](perf-mi210/SUMMARY.md) and are
**not** part of the GitHub release body.

## Current release — v0.20.0 (2026-11-13)

`h3 --info` prints `h3-hip 0.20.0`. v0.19.0 plus a prompt / AdaLN disk
cache, a BK=64 video VAE linear tile on gfx12 and the gfx12 S^T/O^T SDPA
kernel. All three keep the output bytes: the full R9700 matrix below
reproduces every md5 of the 2026-11-06 ledger. Each cell is process E2E in
seconds on `1f92811` (the code of this tag), with the 2026-11-06 ledger (the
v0.18.0 scoreboard) in parentheses; same commands, `H3_DISK_CACHE=0` except
the cache-hit row. Splits, decode, peaks and the MI300X ratios:
[`perf-runs/R9700_2026-11-12.md`](perf-runs/R9700_2026-11-12.md).

| path | 512×512 · 22 frames | 832×480 · 5 s | 864×480 · 15 s | 1344×768 · 5 s ¹ | 1344×768 · 15 s ¹ |
|---|---:|---:|---:|---:|---:|
| `bench/fox-s2.sh` (warm) | 33.6 (35.9) | — | — | — | — |
| fox-s2, disk-cache hit | 12.9 | — | — | — | — |
| `bench/fox-fast.sh` | 46.8 (46.1) | — | — | — | — |
| dense | — | **417.6** (470.9) | **500.7** (600.9) | **1718.2** (2204.7) | **2228.0** (2787.6) |
| `--token-reduction` | — | 297.2 (357.7) | 351.5 (433.1) | 1138.7 (1556.3) | 1402.1 (1745.7) |
| TR, `--reuse 3` (`fox-15s-fast.sh`) | — | — | 273.8 (342.3) | — | — |
| TR schedule (`fox-15s-sched.sh`) | — | — | 272.5 (337.7) | — | — |
| `--fbc` | — | 127.8 (148.6) | 321.2 (399.6) | 394.0 (491.3) | 1326.5 (1643.2) |
| `--sol-attn` | — | 367.6 (423.2) | 413.8 (478.2) | 1386.4 (1743.2) | 1698.5 (1913.9) |
| FastH3 4-step | — | 87.9 (101.5) | 362.5 (419.3) | 232.4 (278.7) | 1010.6 (1254.1) |
| FastH3 + TAEH3 | — | 73.2 (78.9) | 327.7 (368.0) | — | — |
| VSA | — | 88.0 (104.8) | 251.9 (282.1) ³ | — | — |
| VSA + TAEH3 | — | 74.2 (76.8) | 217.7 (225.6) ³ | 172.6 (188.0) | does not fit ² |
| Pika 6-step | — | 101.8 (115.7) | 496.0 (577.1) | 301.9 (371.7) | 1442.2 (1768.4) |
| Pika + TAEH3 | — | 86.1 (97.2) | 457.3 (525.3) | 258.5 (316.9) | — |

¹ `H3_INT8_HOST=1`.
² VSA tile buffers need 11.63 GiB on top of the DiT working set
([`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) KI-006).
³ Needs `H3_INT8_HOST=1` on this canvas too.

Dense SDPA paths are 11–27% faster, more on longer sequences; the video VAE
is about a third faster on every canvas. VSA + TAEH3 gains least (3–8%):
neither its sparse attention nor TAEH3 uses the changed kernels. Only
gfx1201 was run.

## Strix Halo (gfx1151) adaptive step cache (2026-12-14, `halo-tela`)

Lossy `H3_STEP_CACHE=tea`: skips a step when the clean-sample estimate
barely moved, with a separate audio threshold. On by default on gfx1151
since 2026-12-16 (off elsewhere); dense rows on gfx1151 now need
`H3_STEP_CACHE=off`, which `tools/halo_matrix.sh` sets. 832×480 · 5 s,
50 steps, E2E seconds, PSNR against dense. Method, all variants and what was
tried and dropped: [`perf-runs/HALO_TELA_2026-12-14.md`](perf-runs/HALO_TELA_2026-12-14.md).

| path | E2E s | vs dense | video PSNR / SSIM |
|---|---:|---:|---|
| dense | 1756.7 | 1.00× | reference |
| `H3_STEP_CACHE=tea` | 1503.3 | 1.17× | 37.57 / 0.982 |
| `tea`, thresholds 0.20 / 0.20 | 1311.5 | 1.34× | 32.59 / 0.964 |
| `--reuse 2` | 980.3 | 1.79× | 19.85 / 0.758 |
| `--token-reduction` + `tea` | 995.8 | 1.76× | 14.91 / 0.625 |
| `--token-reduction` | 1220.0 | 1.44× | 14.90 / 0.624 |

At 1344×768 · 5 s (`H3_INT8_HOST=1`) the defaults take dense from 7951.0 s
to 6196.8 s (1.28×) at 37.21 dB / 0.980.

## Strix Halo (gfx1151) 1344×768 on v0.21.0 (2026-12-13)

Same box and tree as the 480p block below. Process E2E in seconds, `H3_INT8_HOST=1`,
`H3_DISK_CACHE=0`. Full table, PSNR against dense and md5s:
[`perf-runs/HALO_2026-12-13.md`](perf-runs/HALO_2026-12-13.md).

| path | 1344×768 · 5 s | 1344×768 · 15 s |
|---|---:|---:|
| dense | 7951.0 | 10284.8 |
| `--token-reduction` | 4832.3 | 6340.4 |
| `--fbc` | 1949.0 | 5729.5 |
| `--sol-attn` | 5906.6 | 6789.4 |
| FastH3 4-step | 863.4 | 4449.6 |
| FastH3 + TAEH3 | 759.2 | 3919.4 |
| VSA | 831.8 | 3384.2 |
| VSA + TAEH3 | **567.2** | **3093.3** |
| Pika 6-step | 1270.9 | 6642.1 |
| Pika + TAEH3 | 1015.1 | 6133.0 |

## Strix Halo (gfx1151) on v0.21.0 (2026-12-12)

First gfx1151 run since the R9700 / W7900 work: `a0e6ff3`, `make
HIP_ARCH=gfx1151`, default INT8 DiT, seed 42, `H3_DISK_CACHE=0`, 96 GiB VRAM
carveout / 31 GiB host RAM. Process E2E in seconds with the MI300X ledger
number in parentheses. Every MP4 that has an earlier Halo ledger md5
reproduces it. `hip-test`, the FL2VA `hip-functional` smokes, fox-s2
(`26ab2980…`) and `make serve-regression` pass. Same-machine A/B against the
2026-10-10 tree (`8c9108a`, same bytes): dense 15 s −14.8% E2E, SDPA −19%.
The 2026-10 Halo ledgers used a 32 GiB carveout and are not comparable.
Details, md5s, quality and the `H3_SDPA_WMMA_T=1` timing:
[`perf-runs/HALO_2026-12-12.md`](perf-runs/HALO_2026-12-12.md).

| path | 832×480 · 5 s | 864×480 · 15 s |
|---|---:|---:|
| dense | **1760.7** (166.87) | **2077.5** (213.3) |
| `--token-reduction` | 1220.0 (127.61) | 1412.0 (146.21) |
| TR, `--reuse 3` (`fox-15s-fast.sh`) | — | 1100.5 (117.9) |
| `--fbc` | 442.8 (53.31) | 1259.1 (136.43) |
| `--sol-attn` | 1489.3 (145.62) | 1601.4 (216.53) ¹ |
| FastH3 4-step | 254.0 (30.12) | 987.1 (108.68) |
| FastH3 + TAEH3 | 195.0 (27.72) | 805.6 (89.12) |
| VSA | 241.1 (32.61) | 784.3 (95.06) |
| VSA + TAEH3 | **177.4** (26.02) | **594.8** (76.72) |
| Pika 6-step | 322.6 (34.97) | 1360.2 (137.53) |
| Pika + TAEH3 | 260.5 (28.68) | 1206.7 (119.49) |

`bench/fox-s2.sh` 72.3 s (denoise 3.7 s) and `bench/fox-fast.sh` 82.5 s
(denoise 24.5 s) are load-bound. Halo is 6.8–10.6× MI300X on these rows.
¹ MI300X cell is the older-binary A/B in [`SOL_ATTN.md`](SOL_ATTN.md).
Replay with `tools/halo_matrix.sh` and `tools/halo_matrix_summary.py`.

## v0.19.0 (2026-11-10)

`h3 --info` prints `h3-hip 0.19.0`. First public release with the R9700
work; adds the ComfyUI node (`integrations/comfyui/`) and the `--serve`
changes behind it. The R9700 speedups since v0.18.0 below kept the
checked MP4s identical. The daemon no longer carries Sol-Attn or a LoRA
path from one job into the next. Only gfx1201 was run, and the full R9700
matrix was not retimed for this tag: the 2026-11-06 table under v0.18.0
still stands, plus 1344×768 · 5 s dense at 1985.1 s and the ComfyUI
comparison below.

## v0.18.0 (2026-11-08)

`h3 --info` prints `h3-hip 0.18.0`. Adds the Radeon AI PRO R9700
(`make HIP_ARCH=gfx1201`). On its 32 GiB, DiT and VAE tensors now stay in
VRAM, the INT8 int32 scratch is row-chunked, and 1344×768 runs with
`H3_INT8_HOST=1`. Grouped INT8 no longer falls back to the slow `r64`
kernel above 65535 tokens, so 1344×768 · 15 s outputs differ from v0.17.0
on every ISA. Only gfx1201 was run for this tag; gfx1151, gfx90a and gfx942
were compile-checked ([`KNOWN_ISSUES.md`](KNOWN_ISSUES.md), item X). The
v0.17.0 Pika and MI210 numbers below are unchanged.

### Radeon AI PRO R9700 (gfx1201), 2026-11-06

One R9700 (RDNA4, 64 CUs, 29.86 GiB), `make HIP_ARCH=gfx1201`, default INT8
DiT, one job at a time. Every cell is R9700 process E2E in seconds with the
MI300X ledger number in parentheses. A bare number means MI300X has no
cell; a dash means the case is not in the matrix. Steps / layers / reuse per
canvas follow the MI300X matrix: 50 / 50 / 1 on the 5 s canvases, 20 / 45 / 2
on the 15 s canvases; FastH3, VSA and Pika force their own schedule with
50 layers, `--reuse 1`. Denoise / SDPA / linear splits, peaks, md5s and
PSNR / SSIM versus dense:
[`perf-runs/R9700_2026-11-06.md`](perf-runs/R9700_2026-11-06.md).

| path | 512×512 · 22 frames | 832×480 · 5 s | 864×480 · 15 s | 1344×768 · 5 s ¹ | 1344×768 · 15 s ¹ |
|---|---:|---:|---:|---:|---:|
| `bench/fox-s2.sh` (warm) | 35.9 (10.6) | — | — | — | — |
| `bench/fox-fast.sh` | 46.1 (9.8) | — | — | — | — |
| dense ² | — | **470.9** (166.9) | **600.9** (213.3) | **2204.7** (668.2) | **2787.6** (947.0) |
| `--token-reduction` | — | 357.7 (127.6) | 433.1 (149.0) | 1556.3 (439.6) | 1745.7 (611.7) ² |
| TR, `--reuse 3` (`fox-15s-fast.sh`) | — | — | 342.3 (117.9) | — | — |
| TR schedule (`fox-15s-sched.sh`) | — | — | 337.7 | — | — |
| `--fbc` | — | 148.6 (53.3) | 399.6 (136.4) | 491.3 | 1643.2 ² |
| `--sol-attn` | — | 423.2 (145.6) | 478.2 (216.5) ³ | 1743.2 | 1913.9 (719.2) ² |
| FastH3 4-step | — | 101.5 (30.1) | 419.3 (108.7) | 278.7 (96.5) | 1254.1 ² |
| FastH3 + TAEH3 | — | 78.9 (27.7) | 368.0 (89.1) | — | — |
| VSA | — | 104.8 (32.6) | 282.1 (95.1) ⁴ | — | — |
| VSA + TAEH3 | — | 76.8 (26.0) | 225.6 (76.7) ⁴ | 188.0 (62.2) | does not fit ⁵ |
| Pika 6-step | — | 115.7 (35.0) | 577.1 (137.5) | 371.7 (120.1) | 1768.4 ² |
| Pika + TAEH3 | — | 97.2 (28.7) | 525.3 (119.5) | 316.9 (93.5) | — |

¹ `H3_INT8_HOST=1`; resident INT8 does not fit at 1344×768.
² Measured with the row-chunked grouped INT8 change. The other cells predate
it; their outputs are bit-identical with it and only their linear time
drops (dense: −1 % to −8 % E2E). At 1344×768 · 15 s the change also replaces
a silent fallback above 65535 rows, so those outputs differ.
³ MI300X cell is the older-binary A/B in [`SOL_ATTN.md`](SOL_ATTN.md).
⁴ Needs `H3_INT8_HOST=1` on this canvas too.
⁵ VSA tile buffers need 11.63 GiB on top of the 24 GiB DiT working set;
see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) KI-006.

In v0.19.0: overlapped `H3_INT8_HOST` copies, a leaner
gfx12 SDPA softmax and BF16-stored VAE weights take 1344×768 · 5 s dense to
**1985.1 s** (from 2204.7 s) with the same MP4, and the video VAE peak from
9.5 to 5.3 GiB. BF16 VAE activations then cut the 832×480 · 5 s video VAE
from 21.7 to 16.9 s, again with the same MP4
([`perf-runs/R9700_ANALYSIS_2026-11-07.md`](perf-runs/R9700_ANALYSIS_2026-11-07.md)).

The v0.20.0 numbers are in the section at the top.

Against ComfyUI's native MiniMax-H3 on the same card (same model, steps and
layers, INT8 main linears, fresh processes; h3-hip after VAE BF16
activations), h3-hip denoises 1.39× faster at 864×480 · 20 steps and
finishes the job 1.34× faster; the 4-step turbo rows are 1.48× and 1.27×
whole job, with caveats
([`perf-runs/R9700_COMFYUI_COMPARE_2026-11-09.md`](perf-runs/R9700_COMFYUI_COMPARE_2026-11-09.md)).

Dense is 2.8–3.3× MI300X. fox-s2 and fox-fast are bound by reading ~98 GiB
of weights on a 59 GiB host. The published RTX 5090 numbers for the
1344×768 · 5 s job are 1045.4 s baseline, 708.3 s with Sol-Attn, and
231.2 s full opt.

## v0.17.0 (2026-11-03)

`h3 --info` on that tag prints `h3-hip 0.17.0`. Opt-in `--pika-lora` and
`--pika-ref-lora` merge a rank-128 LoRA and run six renoise steps.
They stay off unless set, and they are not part of the `bench/`
scoreboard. Measured on one MI300X (gfx942), warm cache, default INT8:
832×480 · 5 s is **34.97 s** (28.68 s with `--taeh3`); 1344×768 · 5 s
Prompt 1 is **120.10 s** (93.54 s with `--taeh3`). Commands, the other
canvases, and the comparison still are in [`PIKA.md`](PIKA.md). The
v0.16.0 Halo tables below are unchanged.

MI210 (gfx90a) was retimed on this tree on 2026-11-05 (`9dc75b1`).
Warm fox-s2 / fox-fast are **10.76 s** / **18.97 s**. 864×480 · 15 s
dense is **698 s**, `fox-15s.sh` **476 s**. 1344×768 · 15 s is dense
**3522 s**, token reduction **2158 s**, Sol-Attn **2837 s**. Ledger:
[`perf-runs/MI210_2026-11-05.md`](perf-runs/MI210_2026-11-05.md). The
v0.13 table below keeps the 2026-09-12 MI210 cells.

## v0.16.0 (2026-10-09)

`h3 --info` on that tag prints `h3-hip 0.16.0`. Build with `make HIP_ARCH=gfx1151`,
`gfx90a`, or `gfx942`. Three opt-in FastH3 paths stay off unless the
flag is set: `--fasth3-lora` (dense 4-step LoRA), `--taeh3` (tiny video
decoder), and `--vsa` (sparse video attention, requires the
vsa-datafree adapter). On gfx1151, `--vsa` uses the wave32 rocWMMA fine
kernel unless `H3_VSA_MFMA=0`. They are not part of the `bench/`
scoreboard. The v0.15.0 MI300X tables, the v0.14.0 `--fbc` numbers, and
the v0.13.0 scoreboard below are unchanged.

### Strix Halo side by side (832×480 · 5 s)

gfx1151, 32 GiB VRAM carveout, default INT8 DiT, seed **42**, 124 frames.
Process E2E is `/usr/bin/time` until `h3: wrote`. Dense is 50 steps.
FastH3 and VSA are 4 steps, 50 layers, `--reuse 1`. The rocWMMA rows are
the v0.16.0 fine kernel. Scalar `--vsa` was 529.65 s and 477.89 s with
`--taeh3`.

| path | E2E | denoise | sdpa / linear | video decode |
|---|---:|---:|---|---|
| dense | **3477.57 s** | 3357.873 s | 1494.108 / 1794.197 s | VAE 87.577 s |
| `--fbc` | **697.78 s** | 588.978 s | 256.156 / 315.306 s | VAE 79.157 s |
| FastH3 | **350.38 s** | 237.856 s | 102.924 / 129.796 s | VAE 79.610 s |
| FastH3 + TAEH3 | **299.34 s** | 238.613 s | 103.425 / 130.091 s | TAEH3 28.043 s |
| VSA rocWMMA | **293.71 s** | 180.586 s | 37.802 / 138.081 s | VAE 79.317 s |
| VSA + TAEH3 | **226.69 s** | 183.703 s | 37.718 / 140.917 s | TAEH3 6.689 s |

Peaks are 22.657 GiB (dense), 21.902 GiB (FastH3), and 23.897 GiB (VSA).
The 299.34 s FastH3 + TAEH3 row is the 2026-10-09 naive conv (decode
28.043 s). The tiled conv against the previous run on the same command:

| path | E2E | decode |
|---|---|---|
| 5 s VSA + TAEH3 | **226.69 s** (−8.4% vs 247.59 s) | **6.689 s** (−76%, 4.2× vs 28.111 s) |
| 15 s fox FastH3 + TAEH3 | **1435.79 s** (−16% vs 1706.16 s) | **19.475 s** (−92%, 12.6× vs 245.291 s) |

The 5 s baseline is the per-pixel conv. The 15 s baseline is the full video VAE (1706.16 s, decode 245.291 s). Both 15 s launches peak at 29.522 GiB. About 44 s of the 270 s E2E gap is denoise variance. Ledger:
[`perf-runs/HALO_FASTH3_2026-10-09.md`](perf-runs/HALO_FASTH3_2026-10-09.md).

Quality is a visual check, not a PSNR gate against dense. The 4-step
LoRA is a different schedule and a different composition. On the 5 s
starship clip, dense is a wide view from behind a railing and the
4-step clip stays at the console. On the 15 s fox-15s canvas, FastH3
keeps one engineer, the typing close-up, and the fox in the monitor.
VSA follows that opening and the fox, and frame 361 has a second
person. TAEH3 matches the corresponding 4-step frames and is softer.

### MI300X side by side (5 s and 15 s)

gfx942 on DORobot, default INT8 DiT, seed **42**. Process E2E is
`/usr/bin/time` until `h3: wrote`. These two canvases do not share a step
count or a layer count. FastH3 and VSA reject `--token-reduction`,
`--fbc`, and `--reuse` other than 1, and they keep all 50 layers. The
4-step schedule replaces `--steps` with evaluations at **999, 749, 500,
250**. `all-opt` in both tables is `--token-reduction` on that canvas.
It is not stacked with `--fbc`. The older 15 s bundle
`H3_GPU_SAMPLER=1 H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1` (~2.4 min, denoise
113 s, INT8 VAE 24.6 s) is a different cell and is not the `all-opt` row
below.

Ledger:
[`perf-runs/MI300X_COMPARE_2026-10-07.md`](perf-runs/MI300X_COMPARE_2026-10-07.md).

#### 5 s — input and output

Input: the starship-bridge prompt, `--width 832 --height 480 --seconds 5
--seed 42`. Output: **832×480**, 24 fps, **124 frames**, **5.167 s**,
H.264 + AAC.

| path | steps actually run | layers | reuse | video decode | other flags |
|---|---|---:|---:|---|---|
| dense | 50 | 50 | 1 | full VAE | none |
| all-opt | 50 | 50 | 1 | full VAE | `--token-reduction` |
| `--fbc` | 50, 9 full / 41 skip | 50 | 1 | full VAE | `H3_FBC_REL=0.15`, head 2, tail 2 |
| FastH3 4-step | 4 (999/749/500/250) | 50 | 1 | full VAE | dense-datafree LoRA |
| FastH3 + TAEH3 | 4 | 50 | 1 | TAEH3 | same LoRA, `--taeh3` |
| VSA | 4 | 50 | 1 | full VAE | vsa-datafree, `--vsa`, sparsity 0.9, keep 29 of 280 video tiles |
| VSA + TAEH3 | 4 | 50 | 1 | TAEH3 | same VSA flags, `--taeh3` |

| path | E2E | denoise | sdpa / linear | video decode |
|---|---:|---:|---|---:|
| dense | **166.87 s** | 136.723 s | 75.998 / 49.233 s | 9.807 s |
| all-opt | **127.61 s** | 93.098 s | 46.223 / 36.841 s | 9.826 s |
| `--fbc` | **53.31 s** | 31.177 s | 14.926 / 9.796 s | 9.797 s |
| FastH3 4-step | **30.12 s** | 10.878 s | 6.029 / 3.911 s | 9.628 s |
| FastH3 + TAEH3 | **27.72 s** | 10.910 s | 6.032 / 3.943 s | 3.443 s |
| VSA | **32.61 s** | 9.044 s | 3.811 / 4.300 s | 9.723 s |
| VSA + TAEH3 | **26.02 s** | 9.152 s | 3.947 / 4.276 s | 3.488 s |

VSA and VSA + TAEH3 quote the warmer text-cache launch. A second VSA
launch on that binary was denoise 8.853 s / SDPA 3.682 s and E2E 33.20 s
with a colder text-encoder read.

#### 15 s — input and output

Input: the `bench/fox-15s.sh` prompt, `--width 864 --height 480
--seconds 15 --seed 42`. Output: **864×480**, 24 fps, **362 frames**,
**15.083 s**, H.264 + AAC.

| path | steps actually run | layers | reuse | video decode | other flags |
|---|---|---:|---:|---|---|
| dense | 20, reuse keeps 11 | 45 | 2 | full VAE | no token reduction (2026-09-18) |
| all-opt | 20, reuse keeps 11 | 45 | 2 | full VAE | `fox-15s.sh` `--token-reduction` (2026-10-05) |
| `--fbc` | 11 evaluations, 6 full / 5 skip | 45 | 2 | full VAE | fox-15s knobs, `--fbc` instead of token reduction |
| FastH3 4-step | 4 (999/749/500/250) | 50 | 1 | full VAE | dense-datafree LoRA. The script's reuse 2, 45 layers, and token reduction are rejected |
| FastH3 + TAEH3 | 4 | 50 | 1 | TAEH3 | same FastH3 4-step knobs, `--taeh3` |
| VSA | 4 | 50 | 1 | full VAE | vsa-datafree, `--vsa`, sparsity 0.9, keep 76 of 756 video tiles |
| VSA + TAEH3 | 4 | 50 | 1 | TAEH3 | same VSA flags, `--taeh3`. Latents 107×30×54 |

| path | E2E | denoise | sdpa / linear | video decode |
|---|---:|---:|---|---:|
| dense | **213.3 s** | 175.5 s | — | 28.6 s |
| all-opt | **146.21 s** | 103.950 s | 76.148 / 21.092 s | 28.787 s |
| `--fbc` | **136.43 s** | 92.626 s | 70.770 / 15.939 s | 28.763 s |
| FastH3 4-step | **108.68 s** | 65.727 s | 51.390 / 11.559 s | 28.435 s |
| FastH3 + TAEH3 | **89.12 s** | 65.434 s | 51.144 / 11.526 s | 10.558 s |
| VSA | **95.06 s** | 49.569 s | 34.297 / 12.545 s | 28.526 s |
| VSA + TAEH3 | **76.72 s** | 49.512 s | 34.343 / 12.419 s | 10.698 s |

### First-block cache (`--fbc`)

Off by default. Every denoiser step still runs the first active DiT block.
If the accumulated relative L2 of that block's residual stays under
`H3_FBC_REL` (default **0.15**), the remaining blocks are skipped and a
cached tail residual is added. The first `H3_FBC_HEAD` and last
`H3_FBC_TAIL` steps (default **2**) always run the full DiT. This does
not replace `--reuse`. It cannot be combined with `--token-reduction`,
core reuse above 1, or `--ssd-streaming`.

**Advantage.** On a 50-step, `--reuse 1`, 832×480 · 5 s fixture, `--fbc`
is the fastest lossy path and the closest video to that machine's dense
clip. Consecutive steps are similar (block-0 relative L2 about 0.02), so
**41 of 50** steps skip and both SDPA and linear drop. gfx1151:
**3478 → 698 s** (4.98×), video **16.68 dB / 0.707**. gfx942:
**167 → 53 s** (3.13×), video **16.35 dB / 0.649**. The skip list matches
(full steps 1–2, 11, 22, 33, 41, 46, 49–50).

**Disadvantage.** The soundtrack is worse than Sol-Attn (gfx1151 audio
SNR **3.87 dB** vs 5.2–6.6 dB; gfx942 **1.29 dB** vs 5.3–6.4 dB). On 15 s
`fox-15s` knobs (`--reuse 2`, 20 steps, 45 layers) only 11 steps are
evaluated and they are two scheduler steps apart, so relative L2 sits
around 0.05–0.09 and only **5 of 11** evaluations skip. gfx1151 E2E
**2457 → 2206 s** (−10%), slower than token reduction (**1666 s**) and
Sol-Attn τ=0.5 (**1787 s**); SDPA 1584 → 1331 s while linear stays about
560 s. gfx942 E2E **136 s**, a little under the same-day `fox-15s.sh`
(**146 s**, September was **149 s**) and still slower than
`fox-15s-fast.sh` (**118 s**). No 15 s `--fbc` PSNR versus dense was
measured. Each step syncs once after block 0.

Ledgers:
[`perf-runs/HALO_ONDEVICE_2026-10-05.md`](perf-runs/HALO_ONDEVICE_2026-10-05.md),
[`perf-runs/HALO_SOL_ATTN_2026-09-16.md`](perf-runs/HALO_SOL_ATTN_2026-09-16.md),
[`perf-runs/MI300X_ONDEVICE_2026-10-05.md`](perf-runs/MI300X_ONDEVICE_2026-10-05.md).

### FastH3 4-step LoRA (`--fasth3-lora`)

Off by default, and not part of the v0.14.0 `bench/` scoreboard. The
flag loads the public dense-datafree adapter (809 tensors) into the
official MiniMax-H3 weights, then runs the distilled timesteps
999 / 749 / 500 / 250. Layers stay 50 and `--reuse` stays 1. It does
not combine with `--token-reduction`, `--sol-attn`, `--fbc`, SSD
streaming, or core reuse above 1.

On the MI300X 832×480 · 5 s fixture, default INT8 process E2E is
**30.12 s** against that machine's 50-step dense **166.87 s** (5.54×).
Denoise is **10.878 s** versus **136.723 s** (12.57×), in line with
4/50 evaluations. SDPA is 6.0 s either in BF16 or INT8; INT8 is faster
in the linear layers (5.149 → 3.911 s) and keeps the denoise peak at
21.9 GiB instead of the BF16 38.9 GiB. Video VAE stays ~9.6 s, a third
of the 30 s process. The 4-step picture follows the prompt and is a
different composition from the 50-step clip; BF16 and INT8 match each
other. No PSNR gate was applied.

Ledger:
[`perf-runs/MI300X_FASTH3_2026-10-05.md`](perf-runs/MI300X_FASTH3_2026-10-05.md).

### Pika H3 Flex (`--pika-lora`)

Off by default, and not part of the `bench/` scoreboard. How to
download the adapter and run it is [`PIKA.md`](PIKA.md). The base
checkpoint stays MiniMax-H3. The flag merges the rank-128 FL2VA LoRA
and replaces Euler with six renoise steps at 1000, 750, 500, 250, 100,
40. Layers stay 50 and `--reuse` stays 1. It does not combine with
`--fasth3-lora`, `--token-reduction`, `--sol-attn`, `--fbc`, `--vsa`,
SSD streaming, or core reuse above 1. `--pika-ref-lora` is the same
schedule on the Ref2VA transformer.

One MI300X (gfx942), 2026-11-02, warm cache, default INT8, GPU Euler
sampler. 832×480 · 5 s, seed 42: Pika process E2E **34.97 s** (denoise
16.54 s) and Pika+TAEH3 **28.68 s**, next to FastH3 **30.62 s** on that
machine the same day. 1344×768 · 5 s Prompt 1, seed 0: Pika **120.1 s**,
Pika+TAEH3 **93.5 s**, denoise 75.3 s for six steps (12.6 s/step).
864×480 · 15 s fox prompt, 50 layers, reuse 1, no token reduction:
Pika **137.5 s**, Pika+TAEH3 **119.5 s**. TAEH3 against the full VAE on
the same Pika latents is 32.01 dB / 0.944 (480p) and 31.58 dB / 0.937
(768p). Tables and the comparison still:
[`PIKA.md`](PIKA.md).

On gfx1151 the same 832×480 · 5 s INT8 fixture is **350.38 s** (dense
adapter) and **299.34 s** with `--taeh3`, against that machine's 50-step
dense **3477.57 s**. The 864×480 · 15 s fox canvas, 50 layers and reuse 1,
is **1706.16 s** at a 29.522 GiB peak. Ledger:
[`perf-runs/HALO_FASTH3_2026-10-09.md`](perf-runs/HALO_FASTH3_2026-10-09.md).

### VSA (`--vsa`)

Off by default. It loads the vsa-datafree adapter (856 tensors, including
`to_gate_compress`) on top of the same 4-step schedule. The 5 s INT8
fixture above is the acceptance clip: full video VAE, sparsity 0.9,
tile 64, keep 29 of 280 video tiles, prefix dense. It does not combine
with token reduction, `--sol-attn`, `--fbc`, SSD streaming, or core
reuse above 1.

The first idle-GPU measurement used a 32-lane fine kernel and a BF16
gate GEMM: process E2E **118.70 s**, denoise **85.390 s**, SDPA
**42.443 s**, linear **42.030 s**. That is not the optimized path.

The follow-up quantizes `to_gate_compress` with the existing INT8
weight path and runs the selected 64-token tiles through the same
rocWMMA QK/PV fragments as dense CDNA flash (`H3_VSA_MFMA=0` keeps the
32-lane kernel). On the same idle GPU the process E2E is **31.53 s**,
denoise **9.568 s**, SDPA **4.384 s**, linear **4.226 s**.

The next kernel compacts the selected tile ids and prefetches the next
K/V tile under the MMA, in 32-row chunks. Two idle-GPU launches of that
binary: denoise **8.853 s** / SDPA **3.682 s**, and denoise **9.044 s**
/ SDPA **3.811 s**. Both beat the 31.53 s row and the FastH3 INT8
denoise (10.878 s / 6.029 s). Process E2E on the warmer launch is
**32.61 s**. DiT load on these two launches was 9.171 s and 9.566 s
versus 7.833 s on the 31.53 s row, so the process time does not tighten
even though denoise does. Video VAE stays ~9.7 s.

Stacking that prefetch kernel with `--taeh3` replaces the video VAE.
Two idle-GPU launches: process E2E **26.30 s** and **26.02 s**. The
warmer launch is text 2.434 s, DiT load 9.070 s, denoise 9.152 s
(SDPA 3.947 s, linear 4.276 s), audio 0.511 s, TAEH3 decode **3.488 s**.
That is the fastest 5 s process on this fixture: FastH3 INT8 is 30.12 s,
FastH3 plus TAEH3 is 27.72 s. Frames 0, 62, and 123 still follow the
prompt; the tiny decoder is the softer picture already seen on the
FastH3 TAEH3 clip. The scalar 1665 s SDPA run is not a
performance result.

On the fox-15s canvas (864×480, 362 frames, seed 42, same prompt) the
4-step path cannot take that script's `--reuse 2`, `--layers 45`, or
`--token-reduction`. Idle-GPU process E2E is FastH3 **108.68 s**,
FastH3 plus TAEH3 **89.12 s**, VSA **95.06 s**, VSA plus TAEH3
**76.72 s**. Same-canvas published rows are dense no-TR **213.3 s**
(2026-09-18), `fox-15s.sh` **146.21 s** (2026-10-05), and `--fbc`
**136.43 s** (reuse 2, no TR). Denoise is 65.7 / 65.4 / 49.6 / 49.5 s.
Video decode is 28.4 s for the full VAE and about **10.6 s** for
TAEH3. VSA geometry: 24 prefix tiles, 756 video tiles, keep 76. The
VSA ending frame shows two people in the office; the FastH3 ending
stays one engineer.

Ledgers:
[`perf-runs/MI300X_VSA_2026-10-06.md`](perf-runs/MI300X_VSA_2026-10-06.md),
[`perf-runs/MI300X_FOX15S_FASTH3_2026-10-07.md`](perf-runs/MI300X_FOX15S_FASTH3_2026-10-07.md).

gfx1151 does not launch the CDNA MFMA fine kernel. With `H3_VSA_MFMA`
unset it uses a wave32 rocWMMA fine kernel; `H3_VSA_MFMA=0` keeps the
scalar kernel. On the same 832×480 · 5 s fixture the rocWMMA process is
**293.71 s** (SDPA 37.802 s, denoise 180.586 s) and **226.69 s** with
`--taeh3` (SDPA 37.718 s, TAEH3 6.689 s). The scalar runs were 529.65 s and 477.89 s.
Peak stays 23.897 GiB. Versus the matching scalar clip, video is
19.23 dB / 0.745 and 19.65 dB / 0.757. Ledger:
[`perf-runs/HALO_FASTH3_2026-10-09.md`](perf-runs/HALO_FASTH3_2026-10-09.md).

Prompt 1 at **1344×768 · 5 s** (NVlabs seed 0) is a different fixture.
MI300X process E2E is dense **668.15 s**, all-opt (`--token-reduction`)
**439.64 s**, FastH3 **96.51 s**, VSA+TAEH3 **62.22 s**. The comparison
with the published RTX 5090 and 4×H100 times is
[`perf-runs/MI300X_VS_NVIDIA_768P_2026-10-07.md`](perf-runs/MI300X_VS_NVIDIA_768P_2026-10-07.md).

## v0.13.0 (2026-09-21)

One tree, three timed products. `h3 --info` on that tag prints `h3-hip 0.13.0`.
Build with `make HIP_ARCH=gfx1151`, `gfx90a`, or `gfx942`.

v0.13.0 vs v0.12.0: quality-path CDNA flash SDPA (K/V prefetch + P-tile
LDS pad; 864×480 · 15 s dense **215 → 199 s** on MI300X) and Sol-Attn
past 64k tokens (1344×768 · 15 s). Short-clip process E2E is unchanged
at the noise floor. Halo 15 s rows were not re-timed. MI210 was
retimed on 2026-11-05; the cells below stay the 2026-09-12 numbers.

| Preset | Strix Halo (gfx1151) | MI210 (gfx90a) | MI300X (gfx942) |
|--------|---------------------:|---------------:|----------------:|
| fox-s2 process E2E | ~85–90 s (I/O) | **11.2 s** | **10.6 s** (DiT total **3.2 s**) |
| fox-fast process E2E | ~2 min (I/O) | **19.5 s** | **9.8 s** (DiT total **5.0 s**) |
| 15 s cinematic E2E | **40 min 4 s** (no TR, 2026-09-12) | **12 min 12 s** (no TR, 2026-09-12) | **199 s** (no TR, v0.13) |
| 15 s `./bench/fox-15s.sh` | **26 min 56 s** (2026-09-12) | **8 min 13 s** (2026-09-12) | **149 s** (2026-09-18) |
| 15 s 1344×768 | — | — | dense **947 s** / TR **612 s** / Sol **719 s** |

MI210 short-clip cells and Halo / MI210 15 s rows are `/usr/bin/time` to
the muxed MP4. MI300X short clips and 864×480 TR remain the 2026-09-18
v0.12.0 retake (`b0ff702`). 15 s no-TR **199 s** is the 2026-09-21 quality
SDPA A/B (was **213 s** on v0.12.0). 1.0MP ledger:
[`perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md`](perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md).
Do not compare DiT total to v0.11.0 fox-fast **~12 s**.

Strix Halo (gfx1151) fox-s2 on **v0.9.0** was md5 `1731f95c4aa582597cf83d57f46b8f9e`. On
this tree the default VAE tile is 512 px (1×1), so fox-s2 bytes changed:
`34507f072c5cabbde6592b3f70b8fa35` (2026-09-03). `halo-regression` still
expects the v0.9.0 hash unless you set `H3_FOX_S2_MD5` / `H3_VAE_TILE_PIXELS`.

## Strix Halo (gfx1151) — `main` 2026-09-12

Same box as v0.11.0 (`rocminfo` **gfx1151**, Ryzen AI MAX+ 395 / 8060S).
Retimed the `bench/` presets on `ee49f8c`, plus 15 s **without** TR.

| Preset | E2E | Denoise wall | Video VAE | Peak VRAM | Log |
|--------|----:|-------------:|----------:|----------:|-----|
| **fox-s2** | I/O | **3.81 s** | 13.4 s | 15.1 GiB | [`gfx1151-2026-09-12-fox-s2.log`](perf-runs/gfx1151-2026-09-12-fox-s2.log) |
| **fox-fast** | I/O | **26.4 s** | 7.76 s | 19.7 GiB | [`gfx1151-2026-09-12-fox-fast.log`](perf-runs/gfx1151-2026-09-12-fox-fast.log) |
| **15 s no TR** | **40 min 4 s** | **36 min 7 s** (2167 s) | 171 s | 27.9 GiB | [`gfx1151-2026-09-12-fox-15s-notr.log`](perf-runs/gfx1151-2026-09-12-fox-15s-notr.log) |
| **15 s** `fox-15s.sh` (TR 4:30, reuse 2) | **26 min 56 s** | **22 min 53 s** (1373 s) | 171 s | 27.9 GiB | [`gfx1151-2026-09-12-fox-15s.log`](perf-runs/gfx1151-2026-09-12-fox-15s.log) |
| **15 s-fast** `fox-15s-fast.sh` (TR, reuse 3) | **20 min 44 s** | **16 min 28 s** (988 s) | 171 s | 27.9 GiB | [`gfx1151-2026-09-12-fox-15s-fast.log`](perf-runs/gfx1151-2026-09-12-fox-15s-fast.log) |

15 s no TR split: sdpa **1581 s**, linear 553 s. vs v0.11.0 quality 2198 s /
2446 s: denoise **−1.4%**, E2E **−1.7%**. TR 4:30 vs this no-TR denoise:
**−37%**. fox-s2 / fox-fast denoise is a few percent slower than 3.36 s /
24.5 s on 2026-09-03. Ledger:
[`perf-runs/HALO_2026-09-12.md`](perf-runs/HALO_2026-09-12.md).

## Strix Halo (gfx1151) — v0.11.0 (2026-09-03)

AMD Ryzen AI MAX+ 395 / Radeon 8060S. `h3 --info`: **31 GiB** host, **96 GiB**
max HIP buffer, unified memory. Build: `make HIP_ARCH=gfx1151`. Default DiT is
**INT8** (all ISAs). Peak VRAM is `--profile` `peak=` (live tensors).

VAE default tile is **512 px / 1×1** at 512² and **480 px / 2×1** at 864×480.

### Default (INT8 DiT, no opt-in flags)

| Preset | Command knobs | E2E | Denoise wall | Peak VRAM |
|--------|---------------|----:|-------------:|----------:|
| **fox-s2** | 512² · 22 frames · `--steps 2 --layers 35 --reuse 1` | **~89 s** | **3.36 s** | **15.1 GiB** |
| **fox-fast** | 512² · 22 frames · `--steps 20 --layers 45 --reuse 2` | **~2 min** | **24.5 s** (11 evals) | **19.7 GiB** |
| **15 s cinematic** | 864×480 · 362 f · `--steps 20 --layers 45 --reuse 2` | **40 min 46 s** | **36 min 38 s** (2198 s) | **27.9 GiB** |

15 s split: sdpa **1613 s**, linear 548 s, VAE **174 s** (2×1 @ 480 px, peak
10.2 GiB). E2E **2446 s**. vs v0.9.0 (45.0 min / 2423 s denoise / 207 s VAE
@ 272 px): **−9.4% E2E**, **−9.3% denoise**, **−16% VAE**. Log:
[`perf-runs/long-15s-default-2026-09-03.log`](perf-runs/long-15s-default-2026-09-03.log).

v0.9.0 fox-s2 denoise was 6.3–6.5 s; INT8 workspace reuse on this tree cuts
that to **3.36 s**. fox-s2 / fox-fast **E2E** is still NVMe-bound (~31 GiB
host RAM vs ~107 GiB of weights).

### GPU sampler (`H3_GPU_SAMPLER=1`)

Not a Halo win. fox-s2 denoise 3.36 → **3.51 s**; fox-fast 24.5 → **25.1 s**.
15 s + TR + INT8 VAE: GPU Euler denoise **1390.2 s** vs CPU Euler **1390.6 s**
(same run, detached `nohup`). Earlier agent-attached jobs died at
`denoise enqueue` because the session reaped them; not a HIP bug.

### All optimizations enabled

```bash
H3_GPU_SAMPLER=1 H3_TOKEN_REDUCTION=1 H3_INT8_VAE=1
```

INT8 DiT is already the Strix Halo (gfx1151) default.

| Preset | E2E | Denoise wall | Video VAE | Peak VRAM |
|--------|----:|-------------:|----------:|----------:|
| **fox-s2** | I/O band | **2.41 s** | 4.62 s | **15.1 GiB** |
| **fox-fast** | I/O band | **18.0 s** | 4.58 s | **19.7 GiB** |
| **15 s cinematic** | **27 min 3 s** | **23 min 10 s** (1390 s) | **150 s** | DiT **27.9 GiB** · VAE **3.7 GiB** |

15 s log: [`perf-runs/long-15s-all-opts-2026-09-03.log`](perf-runs/long-15s-all-opts-2026-09-03.log)
(three flags). Same wall clock without sampler:
[`long-15s-tr-int8vae-2026-09-03.log`](perf-runs/long-15s-tr-int8vae-2026-09-03.log).
vs quality path 2446 s / 2198 s / 174 s: **−34% E2E**, **−37% denoise**,
**−14% VAE wall**, VAE peak **10.2 → 3.7 GiB**. DiT peak stays **27.9 GiB**.

INT8 VAE on 15 s: linear **117 → 0.32 s**, other **13 → 104 s** (per-tile
quantize). TR is the denoise lever; GPU sampler is not.

fox-s2 and fox-fast are complete T2VA MP4s (~0.9 s of picture+sound at 24 fps),
not truncated previews. fox-fast matches upstream’s “first fast video”
(`--reuse 2` → 11 DiT evals). The README fox showcase clip is `--layers 50
--reuse 1` and is **not** the fox-fast scoreboard. 15 s cinematic uses the
fox-fast quality knobs at long duration.

```bash
# fox-s2 (short smoke used for HIP A/B)
./h3 --profile -d /path/to/MiniMax-H3 \
  -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 --steps 2 --layers 35 --reuse 1 \
  -o outputs/fox-s2.mp4

# fox-fast (upstream tutorial “first fast video”, without --show)
./h3 --profile -d /path/to/MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur, soft footsteps and wind." \
  --width 512 --height 512 --frames 22 --steps 20 --layers 45 --reuse 2 \
  -o outputs/fox-fast.mp4
```

First invocation pays weight load from disk (~107 GiB on the T2VA path). Repeat
runs still miss the page cache: host RAM on this box is ~31 GiB.

## What changed (high level)

| When | fox-s2 E2E | fox-fast E2E | What landed |
|------|-----------:|-------------:|-------------|
| 2026-08-18 | ~257 s | — | First HIP profile; denoise and VAE were GPU-bound |
| 2026-08-19 | ~117 s | — | INT8 DiT, faster load I/O |
| 2026-08-22 | — | ~213 s | fox-fast measured; denoise still ~105 s |
| **v0.9.0** | **83–87 s** | **95 s** | WMMA attention/linear/conv; weights in the VRAM carveout; AdaLN and VAE load overlap |
| **v0.11.0** | ~89 s I/O | ~2 min I/O | gfx942; INT8 workspace; 480/512 px VAE tiles; 15 s **40 min 46 s** |

The remaining E2E on Halo short clips is mostly NVMe weight I/O. Denoise is a
small slice of fox-s2 and about a fifth of a cold fox-fast. 15 s is still
DiT-SDPA bound.

Upstream [antirez/h3.c](https://github.com/antirez/h3.c) publishes **denoise
wall** on an M5 Max, not T2VA end-to-end. On the same fox-fast knobs that
figure is 16.7 s; HIP fox-fast denoise wall here is **24.5 s**. That ratio mixes two GPUs and
two memory systems and is not a port-quality score.

## MI210 (gfx90a) — `main` 2026-09-12

Same MiniMax-H3 checkpoint. Build: `make HIP_ARCH=gfx90a`. Default DiT is
**INT8** (all ISAs). Four-GPU box: fox gates on `H3_HIP_DEVICE=1`, 15 s on
GPU 2. **64 GiB** VRAM per GPU (`h3 --info` max HIP buffer). Peak VRAM is
`--profile` `peak=` (live tensors). VAE tiles **480 px / 2×1** at 864×480.

Retimed the `bench/` presets on `b04f95c`, plus 15 s **without** TR.

| Preset | E2E | Denoise wall | Video VAE | Peak VRAM | Log |
|--------|----:|-------------:|----------:|----------:|-----|
| **fox-s2** | **11.16 s** | **1.38 s** | 2.63 s | 15.1 GiB | [`gfx90a-2026-09-12-fox-s2.log`](perf-runs/gfx90a-2026-09-12-fox-s2.log) |
| **fox-fast** | **19.50 s** | **9.04 s** | 2.57 s | 19.7 GiB | [`gfx90a-2026-09-12-fox-fast.log`](perf-runs/gfx90a-2026-09-12-fox-fast.log) |
| **15 s no TR** | **12 min 12 s** (732 s) | **10 min 47 s** (647 s) | 71.5 s | 27.9 GiB | [`gfx90a-2026-09-12-fox-15s-notr.log`](perf-runs/gfx90a-2026-09-12-fox-15s-notr.log) |
| **15 s** `fox-15s.sh` (TR 4:30, reuse 2) | **8 min 13 s** (493 s) | **6 min 48 s** (408 s) | 71.4 s | 27.9 GiB | [`gfx90a-2026-09-12-fox-15s.log`](perf-runs/gfx90a-2026-09-12-fox-15s.log) |
| **15 s-fast** `fox-15s-fast.sh` (TR, reuse 3) | **6 min 18 s** (378 s) | **4 min 54 s** (294 s) | 71.6 s | 27.9 GiB | [`gfx90a-2026-09-12-fox-15s-fast.log`](perf-runs/gfx90a-2026-09-12-fox-15s-fast.log) |

15 s no TR split: sdpa **466 s**, linear **168 s**. vs 2026-09-02 INT8 denoise
660 s: **−2%** (now matches the old BF16 647 s). TR 4:30 vs this no-TR denoise:
**−37%**. Ledger:
[`perf-runs/MI210_2026-09-12.md`](perf-runs/MI210_2026-09-12.md).

## MI210 (gfx90a) — v0.11.0 (2026-09-02)

Historical BF16 / INT8 / all-opts A/B on the previous tree. Default DiT is
now INT8; use `H3_INT8_MLP=0` for BF16. Four-GPU box, **64 GiB** per GPU.

### Default (INT8, no opt-in flags) — 2026-09-02

On that tree INT8 was a **VRAM** knob and denoise was slightly slower than
BF16. The 2026-09-12 retune (above) is the current default INT8 scoreboard.

| Preset | Command knobs | E2E | Denoise GPU | Peak VRAM |
|--------|---------------|----:|------------:|----------:|
| **fox-s2** | 512² · 22 f · `--steps 2 --layers 35 --reuse 1` | **11.13 s** | **1.33 s** | **15.1 GiB** |
| **fox-fast** | 512² · 22 f · `--steps 20 --layers 45 --reuse 2` | **19.54 s** | **9.11 s** | **19.7 GiB** |
| **15 s cinematic** | 864×480 · 362 f · `--steps 20 --layers 45 --reuse 2` | **12 min 25 s** | **11 min 00 s** | **27.9 GiB** |

### BF16 DiT (`H3_INT8_MLP=0`) — 2026-09-02

BF16 is available by setting `H3_INT8_MLP=0`. On 2026-09-02, BF16 denoise
matched this table; INT8 was slightly slower (see INT8 rows above). Peak VRAM
is ~41 GiB vs ~28 GiB for INT8.

| Preset | E2E | Denoise GPU | Peak VRAM | vs INT8 denoise |
|--------|----:|------------:|----------:|----------------:|
| fox-s2 | **10.78 s** | **1.25 s** | **25.5 GiB** | 1.0× (same) |
| fox-fast | **18.24 s** | **8.14 s** | **33.0 GiB** | 1.0× (same) |
| 15 s cinematic | **12 min 11 s** | **10 min 47 s** | **41.2 GiB** | 1.0× (same) |

### All optimizations enabled

```bash
H3_INT8_MLP=1 H3_GPU_SAMPLER=1 H3_TOKEN_REDUCTION=1 H3_INT8_VAE=1
```

| Preset | E2E | Denoise GPU | Video VAE | Peak VRAM |
|--------|----:|------------:|----------:|----------:|
| **fox-s2** | **10.88 s** | **1.00 s** | **2.73 s** | **15.1 GiB** |
| **15 s cinematic** | **8 min 21 s** | **416.3 s** | **72.0 s** | **27.9 GiB** |

fox-s2 E2E stays I/O-bound. 15 s all-opts E2E matches CLI `--token-reduction`
on the previous tree (500.8 s): TR does the wall-clock work. INT8 VAE drops
VAE linear 46.0 s → **0.21 s** but VAE **other** goes 4.9 s → **51.1 s**
(per-tile quantize), so VAE wall does not fall. VAE peak **10.2 → 3.7 GiB**.

Logs: `/tmp/h3-mi210/main-perf/`. 15 s reproduce:
[`wiki/Long-video.md`](wiki/Long-video.md).

### 15 s cinematic: BF16 vs INT8 vs All (MI210)

| Metric | BF16 | INT8 DiT | All Opts | Δ BF16→All |
|--------|-----:|---------:|---------:|-----------:|
| **DiT denoise wall** | 646.5 s | 660.0 s | 416.3 s | **−36%** |
| DiT denoise linear | 156.8 s | 167.2 s | 119.8 s | −24% |
| DiT denoise sdpa | 476.9 s | 479.3 s | 285.8 s | **−40%** |
| DiT denoise other | 12.3 s | 12.8 s | 10.5 s | −14% |
| **DiT peak VRAM** | **41.2 GiB** | **27.9 GiB** | **27.9 GiB** | **−32%** |
| **Video VAE wall** | 72.2 s | 72.2 s | 72.0 s | ~0 |
| Video VAE linear | 46.0 s | 46.1 s | 0.21 s | −99% |
| Video VAE other | 4.9 s | 4.9 s | 51.1 s | +10× |
| **Video VAE peak** | **10.2 GiB** | **10.2 GiB** | **3.7 GiB** | **−64%** |
| Text encoder | 2.6 s | 2.7 s | 2.6 s | — |
| Audio VAE | 2.6 s | 2.6 s | 2.6 s | — |
| **E2E total** | **731.2 s** | **745.3 s** | **501.1 s** | **−31%** |

All Opts = `H3_INT8_MLP=1 H3_GPU_SAMPLER=1 H3_TOKEN_REDUCTION=1 H3_INT8_VAE=1`

INT8 DiT linear is slightly **slower** than BF16 hipBLAS on this CDNA2 card.
Token reduction is the 15 s speed path. INT8 VAE is the VRAM path.

### VRAM (MI210, 15 s cinematic)

`--profile` `peak=` (live tensors). Each GPU is **64 GiB**, not 128 GiB.

| | BF16 | INT8 DiT | All opts |
|--|-----:|---------:|---------:|
| Pipeline peak | **41.2 GiB** | **27.9 GiB** | **27.9 GiB** |
| Video VAE peak | **10.2 GiB** | **10.2 GiB** | **3.7 GiB** |

INT8 DiT is the pipeline-peak cut. INT8 VAE is the VAE-peak cut. Default 15 s
already fits a 64 GiB card; all-opts is headroom, not an enablement story.

## MI300X (gfx942) — `main` 2026-09-12

Machine: MI300X. `h3 --info`: **AMD Instinct MI300X VF**
(`gfx942:sramecc+:xnack-`), max HIP buffer **192.0 GiB**. Tree: `origin/main`
@ `d7de7c9`. Build: `make HIP_ARCH=gfx942`. Default DiT is **INT8**.
Model: `/mnt/doscratch/MiniMax-H3`.

Canonical scripts from `bench/`. 15 s **without** TR used `fox-15s.sh` minus
`--token-reduction`. Neither 15 s run used `H3_INT8_VAE` or `H3_GPU_SAMPLER`.

The 2026-09-12 cells below are `--profile` **H3 DiT total**, not process
E2E (including the 15 s rows). Process E2E on tag v0.12.0 (`b0ff702`,
2026-09-18): fox-s2 **10.6 s**, fox-fast **9.8 s**, 15 s no-TR **213 s**,
`fox-15s.sh` **149 s**, `fox-15s-fast.sh` **118 s**.
[`perf-runs/MI300X_2026-09-18_full.md`](perf-runs/MI300X_2026-09-18_full.md).

| Preset | Script | DiT total | Denoise wall | sdpa / linear | Video VAE | Peak |
|--------|--------|-----------------:|-------------:|---------------|----------:|-----:|
| fox-s2 | `bench/fox-s2.sh` | **3.27 s** | **0.29 s** | 0.05 / 0.18 s | 1.34 s | 15.1 GiB |
| fox-fast | `bench/fox-fast.sh` | **5.21 s** | **1.94 s** | 0.39 / 1.17 s | 1.30 s | 19.7 GiB |
| 15 s no TR | quality knobs, no `--token-reduction` | **179.5 s** | **176.2 s** | 139.8 / 28.7 s | 26.8 s | 27.9 GiB |
| 15 s TR 4:30 | `bench/fox-15s.sh` | **114.7 s** | **111.3 s** | 83.4 / 21.1 s | 26.8 s | 27.9 GiB |
| 15 s-fast | `bench/fox-15s-fast.sh` | **83.1 s** | **79.9 s** | 59.8 / 15.1 s | 26.6 s | 27.9 GiB |

`fox-15s.sh` is reuse=2 + `--token-reduction` (default 4:30). `fox-15s-fast.sh`
is reuse=3 + TR (script default 4:30). VAE tiles **2×1 @ 480 px** on all 15 s
runs. VAE wall is unchanged across TR (decode is after DiT).

vs no-TR 15 s denoise: `fox-15s.sh` **−37%**. `fox-15s-fast.sh` **−55%**.

Logs:

- [`gfx942-2026-09-12-fox-s2.log`](perf-runs/gfx942-2026-09-12-fox-s2.log)
- [`gfx942-2026-09-12-fox-fast.log`](perf-runs/gfx942-2026-09-12-fox-fast.log)
- [`gfx942-2026-09-12-fox-15s-notr.log`](perf-runs/gfx942-2026-09-12-fox-15s-notr.log)
- [`gfx942-2026-09-12-fox-15s.log`](perf-runs/gfx942-2026-09-12-fox-15s.log)
- [`gfx942-2026-09-12-fox-15s-fast.log`](perf-runs/gfx942-2026-09-12-fox-15s-fast.log)

## MI300X (gfx942) — 2026-09-18 process E2E

Same SKU, tag **v0.12.0** @ `b0ff702`. `hip-test` and `hip-functional`
passed. Default knobs. Full n-tables:
[`perf-runs/MI300X_2026-09-18_full.md`](perf-runs/MI300X_2026-09-18_full.md).

| Preset | Process E2E | DiT total | Denoise | Video VAE |
|--------|------------:|----------:|--------:|----------:|
| fox-s2 (warm n=5) | **10.6 s** | 3.19 s | **0.291 s** | 1.14 s |
| fox-fast (warm n=5) | **9.8 s** | 5.03 s | **1.94 s** | 1.14 s |
| 15 s no TR | **213 s** | 178.6 s | **175.5 s** | 28.6 s |
| `fox-15s.sh` | **149 s** | 114.2 s | **111.0 s** | 28.7 s |
| `fox-15s-fast.sh` | **118 s** | 83.1 s | **80.1 s** | 28.6 s |

Denoise is unchanged vs 2026-09-12. Process E2E on 15 s is DiT plus
~2.9 s text encoder plus ~28.6 s video VAE.

## MI300X (gfx942) — 2026-09-21 1344×768 · 15 s dense SDPA A/B

Quality-path CDNA flash (`858288f` K/V prefetch + `9f3899f` P-tile LDS
pad) vs the pre-prefetch kernel. Same `fox-15s.sh` prompt and knobs, **no
TR**, `--width 1344 --height 768 --seconds 15` (362 frames, released max
canvas). n=1 each. Ledger:
[`perf-runs/MI300X_2026-09-21_1344x768-15s-sdpa.md`](perf-runs/MI300X_2026-09-21_1344x768-15s-sdpa.md).

| | Process E2E | Denoise | sdpa | Video VAE | Peak | MP4 |
|--|-----------:|--------:|-----:|----------:|-----:|-----|
| before | **1027 s** | 912 s | 824 s | 102 s | 44.3 GiB | same md5 |
| after | **947 s** | 833 s | 744 s | 103 s | 44.3 GiB | same md5 |
| Δ | **−7.8% (−80 s)** | −8.7% | **−9.7%** | 0 | 0 | bit-identical |

Same-day product path (**not stacked**), vs that dense **after** clip.
Sol-Attn previously aborted at 65536 tokens ([issue #10](https://github.com/alexhegit/h3-hip.c/issues/10));
this canvas is **109334** tokens. Ledger:
[`perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md`](perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md).

| | Process E2E | Denoise | sdpa | vs dense PSNR |
|--|-----------:|--------:|-----:|--------------:|
| dense | **947 s** | 833 s | 744 s | — |
| `--token-reduction` | **612 s** (−35%) | 497 s | 430 s | 16.9 dB |
| `--sol-attn` | **719 s** (−24%) | 605 s | 516 s | 17.7 dB |

## MI300X (gfx942) — v0.11.0 (2026-09-02)

Same MiniMax-H3 checkpoint. Build: `make HIP_ARCH=gfx942`. Default DiT is
**192 GiB** VRAM; weight I/O dominates **process E2E** on short presets
(the **E2E** column below is time-to-MP4, not DiT total).

### Default (INT8, no opt-in flags)

| Preset | Command knobs | E2E | Denoise GPU | Peak VRAM | PSNR |
|--------|---------------|----:|------------:|----------:|-----:|
| **fox-s2** | 512² · 22 f · `--steps 2 --layers 35 --reuse 1` | **~14 s** | **0.34 s** | **~79 GiB** | 29.5 dB |
| **fox-fast** | 512² · 22 f · `--steps 20 --layers 45 --reuse 2` | **~12 s** | **1.86 s** | **19.7 GiB** | 29.5 dB |
| **15 s cinematic** | 864×480 · 362 f · `--steps 20 --layers 45 --reuse 2` | **3 min 46 s** | **3 min 39 s** | **27.9 GiB** | 29.5 dB |

### BF16 DiT (`H3_INT8_MLP=0`)

BF16 is available by setting `H3_INT8_MLP=0`. Slower and higher VRAM than INT8.

| Preset | E2E | Denoise GPU | Peak VRAM | PSNR | vs INT8 |
|--------|----:|------------:|----------:|-----:|--------:|
| fox-s2 | **~16 s** | **0.92 s** | **25.7 GiB** | **33.5 dB** | +4 dB |
| fox-fast | **~12 s** | **2.89 s** | **25.4 GiB** | **33.5 dB** | +4 dB |
| 15 s cinematic | **3 min 46 s** | **3 min 39 s** | **25.7 GiB** | **33.5 dB** | +4 dB |

### FP8 DiT (`H3_FP8_MLP=1`, gfx942 only)

**Status:** experimental — not default. Requires hipBLASLt (auto-detected at build).
FP8 E4M3 FNUZ is a gfx942-only ISA feature; on gfx1151/gfx90a the flag is
ignored and falls back to BF16/INT8.

FP8 uses hipBLASLt `HIPBLAS_COMPUTE_32F` with `HIP_R_8F_E4M3_FNUZ` inputs,
FP32 accumulation, and custom epilogue kernels for scale+cast to BF16. FP8
supersedes INT8 when both are set (clears INT8 flags in DIT init).

| Preset | E2E | Denoise GPU | Peak VRAM | PSNR | vs BF16 | vs INT8 |
|--------|----:|------------:|----------:|-----:|--------:|--------:|
| 15 s cinematic | ~221 s | **178.7 s** | **30.9 GiB** | **25.9 dB** | −8 dB | −4 dB |

FP8 weight quantize: per-row absmax with max=240.0 (AMD FNUZ, not OCP 448.0).
Same theoretical peak as INT8 (2,615 TFLOPS) but wider range avoids overflow.
FP8 linear GEMM: 25.5 s vs INT8 28.5 s (−10%) vs BF16 34.6 s (−26%).

### All optimizations enabled

```bash
H3_GPU_SAMPLER=1 H3_TOKEN_REDUCTION=1 H3_INT8_VAE=1
```

| Preset | E2E | Denoise GPU | Video VAE | Peak VRAM | PSNR |
|--------|----:|------------:|----------:|----------:|-----:|
| **fox-s2** | **~8 s** | **0.34 s** | **~1.3 s** | **~30 GiB** | 20.4 dB |
| **15 s cinematic** | **~2.4 min** | **113 s** | **24.6 s** | **~32 GiB** | 20.4 dB |

With TR schedule (`H3_TOKEN_REDUCTION_SCHEDULE="0:4:50,10:4:45,20:4:30"`):

| Preset | E2E | Denoise GPU | PSNR | vs all-opts |
|--------|----:|------------:|-----:|------------:|
| **15 s cinematic** | **~1.85 min** | **79.3 s** | **~19 dB** | −30% denoise |

INT8 is now the default on all ISAs. MI300X denoise is ~3.5× faster than
MI210 on the same 15 s no-TR path (186 s vs 647 s). fox-s2 / fox-fast E2E is
I/O-bound on both CDNA cards.

MI300X profile breakdown (15 s cinematic, BF16):
- **SDPA (flash MFMA)**: 144.5 s — **77%** of denoise
- **Linear GEMM (hipBLAS)**: 34.4 s — 18%
- **Other (norms, activations,)**: 7 s — 4%

### 15 s cinematic: BF16 vs INT8 comparison (MI300X)

| Metric | BF16 | INT8 DiT | All Opts | Δ BF16→All |
|--------|-----:|---------:|---------:|-----------:|
| **DiT denoise wall** | 186.3 s | 180.0 s | 112.9 s | **−39%** |
| DiT denoise linear | 34.6 s | 28.5 s | 20.9 s | −40% |
| DiT denoise sdpa | 144.1 s | 143.7 s | 85.7 s | −41% |
| DiT denoise other | 7.0 s | 7.1 s | 6.2 s | −11% |
| DiT weight-load | 1.9 s | 2.3 s | 2.1 s | +11% |
| **DiT peak VRAM** | **41.1 GiB** | **27.8 GiB** | **27.8 GiB** | **−32%** |
| **Video VAE wall** | 29.1 s | 29.0 s | **24.6 s** | **−15%** |
| Video VAE linear | 17.8 s | 17.8 s | 0.10 s | −99% |
| Video VAE other | 3.9 s | 3.9 s | 15.9 s | +308% |
| **Video VAE peak** | **9.4 GiB** | **9.4 GiB** | **3.7 GiB** | **−61%** |
| Text encoder | 2.5 s | 2.5 s | 2.5 s | — |
| Audio VAE | 0.8 s | 0.8 s | 0.8 s | — |
| **E2E total** | **~219 s** | **~212 s** | **~142 s** | **−35%** |
| **PSNR** | **33.5 dB** | **29.5 dB** | **20.4 dB** | **−13 dB** |

All Opts = `H3_INT8_MLP=1 H3_GPU_SAMPLER=1 H3_TOKEN_REDUCTION=1 H3_INT8_VAE=1`

INT8 DiT linear GEMM: 34.6 s → 28.5 s (−18%). GPU sampler eliminates CPU-GPU
latent round-trips: sdpa 144.1 s → 85.7 s (−41%). INT8 VAE linear: 17.8 s →
0.10 s (99× faster). VAE tile size 480 px (4→2 tiles/chunk) reduces VAE
"other" from 21.0 s to 15.9 s (−24%).

### Optimization: INT8 DiT (`H3_INT8_MLP=1`)

Pre-allocated INT8 workspace eliminates 2497 GiB of per-block allocation churn.
Denoise encode time dropped from 179 s to 0.06 s. INT8 denoise GPU time
(1.86 s) is 33% faster than BF16 (2.86 s) on fox-fast.

**VRAM impact:** INT8 DiT reduces DiT weight memory from ~62 GiB to ~28 GiB
(BF16→INT8), but peak VRAM increases to ~79 GiB for fox-s2 due to the
quantize workspace allocation pattern. fox-fast stays at ~20 GiB.

### Optimization: GPU Euler sampler (`H3_GPU_SAMPLER=1`)

Keeps latents on GPU across Euler steps, eliminating CPU-GPU round-trips.
fox-s2 denoise: 1.95 s → 0.84 s (57% faster). fox-fast denoise: 2.89 s →
2.76 s (4.5% faster).

**VRAM impact:** +0.2 GiB for latent buffers (negligible).

### Optimization: Token reduction (`H3_TOKEN_REDUCTION=1`)

Drops half spatial width in middle layers (blocks 4–30). 15 s cinematic denoise:
185.7 s → 116.8 s (37% faster).

**Quality impact (5 s test, PSNR vs no TR):**
- TR 4:30: **20.4 dB** — spatial detail (fur, textures) softens in middle blocks,
  temporal consistency preserved, scene structure intact
- TR schedule 50→45→30: **19.3 dB** — wider early range = more blur in early steps
- reuse=3 + TR 4:45: **~15 dB** — noticeable softness, suitable for previews

**VRAM impact:** Strix Halo (gfx1151) 15 s default peak is **27.9 GiB** (not ~48 GiB).
The 2026-09-02 TR run peaked at **25.7 GiB** in denoise.

### Optimization: Video VAE INT8 (`H3_INT8_VAE=1`)

Quantizes VAE linear weights to INT8 on-the-fly with persistent workspace.
INT8 GEMMs are 37× faster (2.6 s → 0.07 s) but per-tile input quantize
overhead adds ~21 s GPU time.

**VRAM impact:** −6.5 GiB for Video VAE (9.4→2.9 GiB peak). Total VAE
allocation drops from 175.6 GiB to 11.7 GiB with persistent workspace.
Best for VRAM-constrained scenarios; quality impact negligible for decoding.

### Fused quantize+GEMM kernel (experimental, not default)

`h3_launch_linear_int8_f32_fused` combines F32→INT8 quantization and INT8 GEMM
into a single kernel launch, eliminating the intermediate INT8 buffer. Available
via `h3_gpu_linear_f32_int8_fused()` but **not called by default**.

**Why not default:** the fused kernel reads F32 input twice (scales + quantize)
vs non-fused reading F32 once + INT8 once (4× smaller). For long sequences the
extra bandwidth cost outweighs the kernel-launch savings:

| Scenario | Non-fused VAE | Fused VAE | Delta |
|----------|-------------:|----------:|------:|
| fox-s2 (22 f) | 1.21 s | 1.81 s | +50% |
| 15 s cinematic (362 f) | 28.1 s | 58.0 s | +107% |

**When to use:** VRAM-constrained scenarios where the INT8 intermediate buffer
(9.4 GiB for fox-s2) cannot be afforded. The fused path reduces VAE peak from
9.4→2.9 GiB (−69%) at the cost of slower execution.

### VAE tile size optimisation (default 480 px on MI300X)

`configured_tile_pixels()` scans tile sizes from 256 to 512 px (step 16) and
picks the size that minimises `tiles × pixels²`. The extended scan range
(previously capped at 320 px) allows the optimizer to select larger tiles
that reduce per-chunk tile count.

| Resolution | Old tile | New tile | Tiles Δ | VAE Δ |
|------------|---------|---------|---------|-------|
| 512×512 (fox-s2) | 288 (2×2=4) | **512** (1×1=1) | −75% | ~same |
| 864×480 (15 s cinematic) | 272 (2×4=8) | **480** (1×2=2) | −75% | **−12%** |

15 s cinematic impact (MI300X, all-opts):
- VAE total: 28.1 s → **24.6 s** (−12%)
- VAE other: 21.0 s → 15.9 s (−24%); fewer tiles = less per-tile quantize
- VAE sdpa: 1.9 s → 4.5 s (+137%); longer per-tile sequences (2028→6305)
- Submissions: 168 → 42 (−75%)
- VAE peak VRAM: 2.9 GiB → **3.7 GiB** (+29%, still << 192 GiB)

Override at runtime: `H3_VAE_TILE_PIXELS=272` restores old behaviour.

Optional **`--token-reduction`** (off by default; same CLI as h3-spark.c):
pairs middle-block video tokens so long-N SDPA shrinks. Do not replace the
**tagged** quality-path row with these numbers. Halo no-TR on current `main`
is **40 min 4 s** (2026-09-12); v0.11.0 was 40 min 46 s.

| | quality path | **`--token-reduction`** | **TR schedule** |
|--|--:|--:|--:|
| Strix Halo (gfx1151) 15 s E2E | **40 min 4 s** (2026-09-12) | **26 min 56 s** (`fox-15s.sh`) | — |
| MI210 (gfx90a) 15 s E2E | **12 min 12 s** (2026-09-12) | **8 min 13 s** (`fox-15s.sh`); [MI210_2026-09-12.md](perf-runs/MI210_2026-09-12.md) | — |
| MI300X (gfx942) 15 s E2E | 3 min 46 s (29.5 dB) | **~2.5 min** (20.4 dB, −34%) | **~1.85 min** (~19 dB, −55%) |

### TR schedule benchmark (MI300X, 5 s video)

`H3_TOKEN_REDUCTION_SCHEDULE` provides per-step TR range control. Tested on
864×480, 20 steps, 45 layers, reuse=2:

| Config | DiT denoise | vs no TR | PSNR vs no TR |
|--------|------------|---------|---------------|
| no TR (baseline) | 30.5 s | — | gold |
| `--token-reduction` (TR 4:30) | 20.4 s | −33% | 20.4 dB |
| Schedule `0:4:50,10:4:45,20:4:30` | 15.4 s | −50% | 19.3 dB |
| Schedule `0:4:50` (full) | 14.3 s | −53% | lower |
| Schedule `0:4:50,10:0:0` (partial) | 23.2 s | −24% | 19.0 dB |

On-demand bench (not the default `bench/` scoreboard):
`./bench/fox-15s-sched.sh` sets `H3_TOKEN_REDUCTION_SCHEDULE` on the same
15 s reuse=2 knobs as `fox-15s.sh`. Halo / MI210 / v0.12.0 MI300X 15 s
schedule times are not on the 2026-09-12 scoreboard yet
([issue #4](https://github.com/alexhegit/h3-hip.c/issues/4)).

TR schedule auto-enables TR without `--token-reduction`. `STEP:0:0` disables
TR from that step onward for quality recovery in later denoising steps.

Strix Halo fox-fast denoise 34.6 s → 25.8 s was already measured at v0.9.0.

### Sol-Attn (`--sol-attn`, off by default)

Quality path stays **dense**. `--sol-attn` is lossy long-sequence SDPA.
**MI210, MI300X, and Strix Halo have fixed-seed 15 s no-TR A/Bs.**
Do not put these numbers on the tagged quality-path scoreboard.
Full write-up: [`SOL_ATTN.md`](SOL_ATTN.md).

MI210 (`gfx90a`) 15 s cinematic, **no TR**, τ=0.5, versus the same-run dense
baseline:

| | dense (quality) | `--sol-attn` | vs dense |
|--|--:|--:|--:|
| E2E | 725.31 s | 593.04 s | **−18.2%** |
| denoise | 634.95 s | 502.89 s | **−20.8%** |
| SDPA | 456.21 s | 324.38 s | **−28.9%** |
| video PSNR / SSIM | — | 18.73 dB / 0.712 | preview vs dense |
| audio SNR | — | 6.69 dB | large drop |

MI300X (`gfx942`) same knobs:

| | dense (quality) | `--sol-attn` | vs dense |
|--|--:|--:|--:|
| E2E | 242.53 s | 216.53 s | **−10.7%** |
| denoise | 182.92 s | 135.87 s | **−25.7%** |
| SDPA | 142.59 s | 96.20 s | **−32.5%** |
| video PSNR / SSIM | — | 19.19 dB / 0.721 | preview vs dense |
| audio SNR | — | 8.69 dB | large drop |

Strix Halo (`gfx1151`) uses its separate wave32 rocWMMA path:

| | dense (quality) | `--sol-attn` | vs dense |
|--|--:|--:|--:|
| E2E | 2457.04 s | 1786.72 s | **−27.3%** |
| denoise | 2170.15 s | 1506.12 s | **−30.6%** |
| SDPA | 1583.50 s | 917.19 s | **−42.1%** |
| video PSNR / SSIM | — | 19.55 dB / 0.721 | preview vs dense |
| audio SNR | — | 10.99 dB | approximate |

Halo's 44,800-token kernel is **2.27x** faster at tau 0.5; keep-all is
bit-identical at every measured sequence length. Full run:
[`perf-runs/HALO_SOL_ATTN_2026-09-15.md`](perf-runs/HALO_SOL_ATTN_2026-09-15.md).

Same-seed Halo **three-way** (2026-09-16; no stack): TR E2E **1666.33 s**
at **18.23 dB / 0.667** and **3.11 dB** audio vs dense; Sol-Attn E2E
**1786.72 s** at **19.55 dB / 0.721** and **10.99 dB** audio. TR is
faster; Sol-Attn is closer to dense. Blocking diverges on all three —
see the triptych
[`fox-15s-3way-compare-gfx1151.mp4`](../assets/showcase/fox-15s-3way-compare-gfx1151.mp4)
and [`SOL_ATTN.md`](SOL_ATTN.md). Ledger:
[`perf-runs/HALO_SOL_ATTN_2026-09-16.md`](perf-runs/HALO_SOL_ATTN_2026-09-16.md).

fox-s2 stays dense (`H3_SOL_ATTN_MIN_SEQ` default 4096). Do not combine with
`--token-reduction` unless you accept compounded quality loss. `fox-15s.sh`
TR 4:30 is **lossy vs no-TR** on Halo (not PSNR=inf).

Sequences **>65536** tokens (1344×768 · 15 s is **109334**) use
dynamic-shared Sol-Attn routing; 480p still uses the original LDS tables.
MI300X 1.0MP three-way vs dense-after: TR E2E **612 s / 16.9 dB**, Sol-Attn
**719 s / 17.7 dB** (dense **947 s**).
[`perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md`](perf-runs/MI300X_2026-09-21_1344x768-15s-tr-sol.md).

## VRAM optimization summary (MI300X, 15 s cinematic)

| Component | BF16 baseline | Optimized | Savings | Mechanism |
|-----------|-------------:|----------:|--------:|-----------|
| DiT weights | 62 GiB | **28 GiB** | **−55%** | INT8 weight quantization |
| DiT activations | 14 GiB | **8 GiB** | **−43%** | Token reduction (middle layers) |
| DiT peak | 41 GiB | **28 GiB** | **−32%** | Combined INT8 + token reduction |
| Video VAE weights | 9.4 GiB | **3.7 GiB** | **−61%** | INT8 weight quantization + 480 px tiles |
| Video VAE alloc churn | 175.6 GiB | **11.7 GiB** | **−93%** | Persistent workspace buffers |
| **Pipeline peak** | **~50 GiB** | **~32 GiB** | **−36%** | All opts combined |

The VRAM reductions enable running 15 s cinematic on GPUs with 32 GiB VRAM,
which was previously impossible (required ~50 GiB). The INT8 VAE path
(`H3_INT8_VAE=1`) combined with 480 px tiles reduces VAE peak from 9.4 to
3.7 GiB (−61%).

## FP8 DiT (MI300X, gfx942 only)

FP8 (`H3_FP8_MLP=1`) uses E4M3 FNUZ format with hipBLASLt GEMM.
Default weight quantization clip=0.95 (`H3_FP8_CLIP` env var, range 0.5–1.0).
FP8 only runs on gfx942; on other ISAs the flag is ignored with a warning.

### Quick start

```bash
# FP8 DiT on MI300X (all opts)
H3_FP8_MLP=1 H3_INT8_VAE=1 H3_TOKEN_REDUCTION=1 ./h3 ...

# FP8 DiT + INT8 VAE (recommended for long video)
H3_FP8_MLP=1 H3_INT8_VAE=1 ./h3 ...

# Fine-tune clip factor (optional, default 0.95)
H3_FP8_MLP=1 H3_FP8_CLIP=0.90 ./h3 ...
```

### 15 s cinematic full T2VA E2E (864×480, 362 frames, 20 steps, 45 layers)

| Phase | BF16 | INT8 (all opts) | FP8 (clip=0.95) |
|-------|-----:|----------------:|----------------:|
| Text encoder | 2.8 s | 2.6 s | 2.5 s |
| DiT load | 3.9 s | 3.2 s | 3.1 s |
| DiT denoise | 185.8 s | 180.7 s | **175.9 s** |
| DiT total | 189.7 s | 183.9 s | **179.1 s** |
| Audio VAE | 0.8 s | 1.4 s | 0.8 s |
| Video VAE | 28.1 s | 25.0 s | **25.0 s** |
| **E2E** | **~221 s** | **~213 s** | **~207 s** |
| Peak VRAM | 41.1 GiB | 27.8 GiB | **30.9 GiB** |

FP8 E2E **−6% vs BF16**, **−3% vs INT8**. Peak VRAM **−25% vs BF16**.

### Precision (fox-s2, frame 0, vs BF16 baseline)

| Metric | INT8 | FP8 clip=1.0 | FP8 clip=0.95 |
|--------|-----:|-------------:|--------------:|
| PSNR | 29.51 dB | 24.65 dB | **25.85 dB** |
| SSIM | 0.927 | 0.903 | **0.910** |

FP8 clip=0.95 improves PSNR +1.2 dB over clip=1.0. INT8 remains higher quality
(29.5 vs 25.9 dB) due to 7-bit integer vs FP8 E4M3 3-bit mantissa.

### ISA compatibility

| ISA | `H3_FP8_MLP=1` behaviour | Recommended path |
|-----|--------------------------|------------------|
| gfx942 (MI300X) | FP8 enabled (hipBLASLt) | `H3_FP8_MLP=1` |
| gfx90a (MI210) | **ignored** with warning | INT8 (default) |
| gfx1151 (Strix Halo) | **ignored** with warning | INT8 (default) |

Note: FP8 QKV projection disabled (`fp8_qkv = 0`) — fused QKV+RoPE+norm path
needs special FP8 handling not yet implemented.

## How a GitHub Release should quote this

Paste the **current** summary table (all three ISAs). Do not paste phase splits,
KEEP/REJECT lists, or Metal ratio tables into the release body.
