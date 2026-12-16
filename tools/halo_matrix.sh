#!/usr/bin/env bash
# gfx1151 (Strix Halo) replay of the MI300X 5 s / 15 s matrix
# (docs/perf-runs/MI300X_COMPARE_2026-10-07.md), one case at a time.
#
# Same canvases, prompts, seed 42 and adapters as the R9700 replay
# (docs/perf-runs/R9700_2026-11-12.md). H3_DISK_CACHE=0 so every row encodes
# its prompt like the ledgers, and H3_STEP_CACHE=off so a dense row runs every
# step on gfx1151 (where the step cache is on by default); a case can still
# set H3_STEP_CACHE in its env field. Each case writes
#   docs/perf-runs/gfx1151-$TAG-<canvas>-<case>.log   (--profile + /usr/bin/time)
#   $OUTDIR/<canvas>-<case>.mp4
# and one TSV row in docs/perf-runs/gfx1151-$TAG-matrix.tsv. A case whose log
# already holds an "E2E" line is skipped, so the script can be re-run.
#
# Usage:
#   H3_MODEL=/path/to/MiniMax-H3 ./tools/halo_matrix.sh [options]
#     --tag TAG        log/TSV tag (default: today, YYYY-MM-DD)
#     --only A,B,...   run only these <canvas>-<case> names
#     --list           print the case names in run order and exit
#     --force          re-run cases that already have a log
#     --size 1344x768  run every case on a 1344x768 canvas with H3_INT8_HOST=1
#                      (the R9700 1344 columns' setting); 5 s cases keep the
#                      starship prompt, 15 s cases keep the fox prompt
#
# Adapters (defaults match tools/download_*.sh run from the repo root):
#   H3_FASTH3_LORA  ./FastH3-4-step-LoRA/dense-datafree/adapter_model.safetensors
#   H3_VSA_LORA     ./FastH3-4-step-LoRA/vsa-datafree/adapter_model.safetensors
#   H3_TAEH3        ./FastH3-4-step-LoRA/taeh3.safetensors
#   H3_PIKA_LORA    ./Pika-H3-Flex/fl2va/adapter.safetensors
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

MODEL="${H3_MODEL:-/home/amd/HF-MODELS/MiniMax-H3}"
TAG="$(date +%Y-%m-%d)"
ONLY=""
LIST=0
FORCE=0
SIZE=""
LORA="${H3_FASTH3_LORA:-./FastH3-4-step-LoRA/dense-datafree/adapter_model.safetensors}"
VSA_LORA="${H3_VSA_LORA:-./FastH3-4-step-LoRA/vsa-datafree/adapter_model.safetensors}"
TAE="${H3_TAEH3:-./FastH3-4-step-LoRA/taeh3.safetensors}"
PIKA="${H3_PIKA_LORA:-./Pika-H3-Flex/fl2va/adapter.safetensors}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) TAG="$2"; shift ;;
        --only) ONLY="$2"; shift ;;
        --list) LIST=1 ;;
        --force) FORCE=1 ;;
        --size) SIZE="$2"; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "halo_matrix: unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

STARSHIP='Cinematic push-in on a starship bridge: a captain in a high-collared navy tunic stands silhouetted at the observation window as a dreadnought armada charges its hyperdrives. A blinding flash, the bridge shudders, and the fleet is gone.'

# Same text as bench/fox-15s.sh.
FOX15="15 seconds, 16:9 landscape cinematic. A lone software engineer works late in a dim home office lit only by monitor glow and a desk lamp. Photoreal live-action feel with subtle handheld camera breathing.

[0–3 seconds] Medium shot from behind the desk. Code scrolls on dual monitors; warm red accent light reflects on glass. Ambient: quiet keyboard clicks, soft fan hum, distant city rain.

[3–6 seconds] Slow push-in over the shoulder. On screen, glowing matrix tiles and magenta wavefronts visualize a neural network training. The engineer pauses, sips coffee. Sound: gentle electronic pulse, a single soft notification chime.

[6–9 seconds] Cut to close-up of hands typing, then rack focus to a small window showing a red fox walking through digital snow inside the monitor reflection. Sound: rising synthesized tone, subtle wind.

[9–12 seconds] Smooth lateral move across the desk: terminal windows, GPU metrics, and a grid of video frames assembling on screen. Warm amber grade, volumetric dust in the lamp beam.

[12–15 seconds] Controlled pullback reveals the full workspace at rest. The engineer leans back, satisfied. Sound: clean final impact, room tone fades.

No readable text, no logos, no subtitles. Premium technology documentary aesthetic."

# name | prompt var | canvas args | per-case args | optional env. Order: cheap rows first.
CASES=(
    "5s-fbc|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1 --fbc"
    "5s-fasth3|STARSHIP|--width 832 --height 480 --seconds 5|--fasth3-lora $LORA --layers 50 --reuse 1"
    "5s-fasth3-taeh3|STARSHIP|--width 832 --height 480 --seconds 5|--fasth3-lora $LORA --taeh3 $TAE --layers 50 --reuse 1"
    "5s-vsa|STARSHIP|--width 832 --height 480 --seconds 5|--fasth3-lora $VSA_LORA --vsa --layers 50 --reuse 1"
    "5s-vsa-taeh3|STARSHIP|--width 832 --height 480 --seconds 5|--fasth3-lora $VSA_LORA --vsa --taeh3 $TAE --layers 50 --reuse 1"
    "5s-pika|STARSHIP|--width 832 --height 480 --seconds 5|--pika-lora $PIKA --layers 50 --reuse 1"
    "5s-pika-taeh3|STARSHIP|--width 832 --height 480 --seconds 5|--pika-lora $PIKA --taeh3 $TAE --layers 50 --reuse 1"
    "15s-fbc|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 2 --fbc"
    "15s-fasth3|FOX15|--width 864 --height 480 --seconds 15|--fasth3-lora $LORA --layers 50 --reuse 1"
    "15s-fasth3-taeh3|FOX15|--width 864 --height 480 --seconds 15|--fasth3-lora $LORA --taeh3 $TAE --layers 50 --reuse 1"
    "15s-vsa|FOX15|--width 864 --height 480 --seconds 15|--fasth3-lora $VSA_LORA --vsa --layers 50 --reuse 1"
    "15s-vsa-taeh3|FOX15|--width 864 --height 480 --seconds 15|--fasth3-lora $VSA_LORA --vsa --taeh3 $TAE --layers 50 --reuse 1"
    "15s-pika|FOX15|--width 864 --height 480 --seconds 15|--pika-lora $PIKA --layers 50 --reuse 1"
    "15s-pika-taeh3|FOX15|--width 864 --height 480 --seconds 15|--pika-lora $PIKA --taeh3 $TAE --layers 50 --reuse 1"
    "15s-fast|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 3 --token-reduction"
    "5s-fbc-t1|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1 --fbc|H3_SDPA_WMMA_T=1"
    "15s-fbc-t1|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 2 --fbc|H3_SDPA_WMMA_T=1"
    "5s-tr|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1 --token-reduction"
    "5s-tr-r2|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 2 --token-reduction"
    "5s-sc-cal|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_THRESH=0"
    "5s-r2|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 2"
    "5s-sc-tea|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_THRESH=0.10 H3_STEP_CACHE_AUDIO_THRESH=0.15"
    "5s-sc-taylor|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=taylor H3_STEP_CACHE_THRESH=0.10 H3_STEP_CACHE_AUDIO_THRESH=0.15"
    "5s-sc-tea-wide|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_THRESH=0.30 H3_STEP_CACHE_AUDIO_THRESH=0.30 H3_STEP_CACHE_WARMUP=0.1 H3_STEP_CACHE_COOLDOWN=0.1"
    "15s-dense-r1|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 1"
    "15s-sc-tea|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 1|H3_STEP_CACHE=tea"
    "15s-sc-tea-a20|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_AUDIO_THRESH=0.20"
    "15s-sc-tea-a20-m1|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_AUDIO_THRESH=0.20 H3_STEP_CACHE_MAX_SKIPS=1"
    "15s-sc-tea-auto|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 1|H3_STEP_CACHE=tea"
    "5s-tr-sc-tea|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1 --token-reduction|H3_STEP_CACHE=tea"
    "5s-sc-tea-mid|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=tea H3_STEP_CACHE_THRESH=0.20 H3_STEP_CACHE_AUDIO_THRESH=0.20"
    "5s-sc-taylor-wide|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1|H3_STEP_CACHE=taylor H3_STEP_CACHE_THRESH=0.30 H3_STEP_CACHE_AUDIO_THRESH=0.30 H3_STEP_CACHE_WARMUP=0.1 H3_STEP_CACHE_COOLDOWN=0.1"
    "15s-tr|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 2 --token-reduction"
    "15s-sol|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 2 --sol-attn"
    "5s-sol|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1 --sol-attn"
    "15s-dense|FOX15|--width 864 --height 480 --seconds 15|--steps 20 --layers 45 --reuse 2"
    "5s-dense|STARSHIP|--width 832 --height 480 --seconds 5|--steps 50 --layers 50 --reuse 1"
)

if [[ "$LIST" -eq 1 ]]; then
    for c in "${CASES[@]}"; do echo "${c%%|*}"; done
    exit 0
fi

PERF="$ROOT/docs/perf-runs"
OUTDIR="${H3_MATRIX_OUT:-$ROOT/outputs/halo-$TAG}"
TSV="$PERF/gfx1151-$TAG-matrix.tsv"
mkdir -p "$OUTDIR"
[[ -f "$TSV" ]] || printf 'case\te2e_s\tmd5\texit\n' > "$TSV"

wanted() {
    [[ -z "$ONLY" ]] && return 0
    [[ ",$ONLY," == *",$1,"* ]]
}

echo "=== halo matrix tag=$TAG model=$MODEL out=$OUTDIR ==="
for c in "${CASES[@]}"; do
    IFS='|' read -r name pvar canvas extra envs <<<"$c"
    wanted "$name" || continue
    log="$PERF/gfx1151-$TAG-$name.log"
    mp4="$OUTDIR/$name.mp4"
    if [[ "$FORCE" -eq 0 && -f "$log" ]] && grep -q '^E2E ' "$log" &&
       ! grep -q '^Command exited with non-zero' "$log"; then
        echo "skip $name (log has a clean E2E)"
        continue
    fi
    prompt="${!pvar}"
    envs_run="$envs"
    if [[ -n "$SIZE" ]]; then
        W="${SIZE%x*}"; H="${SIZE#*x}"
        canvas="${canvas/--width 832 --height 480/--width $W --height $H}"
        canvas="${canvas/--width 864 --height 480/--width $W --height $H}"
        envs_run="H3_INT8_HOST=1 $envs"
    fi
    echo "=== $name: $(date '+%F %T') ==="
    # shellcheck disable=SC2086
    env H3_DISK_CACHE=0 H3_STEP_CACHE=off $envs_run /usr/bin/time -f 'E2E %e s' ./h3 --profile -d "$MODEL" \
        -p "$prompt" $canvas --seed 42 $extra -o "$mp4" > "$log" 2>&1
    rc=$?
    md5=$(md5sum "$mp4" 2>/dev/null | awk '{print $1}')
    e2e=$(grep -E '^E2E ' "$log" | tail -1 | awk '{print $2}')
    printf '%s\t%s\t%s\t%s\n' "$name" "${e2e:-}" "${md5:-}" "$rc" >> "$TSV"
    echo "done $name rc=$rc E2E=${e2e:-?} md5=${md5:-?}"
done
echo "=== halo matrix finished: $(date '+%F %T') ==="
