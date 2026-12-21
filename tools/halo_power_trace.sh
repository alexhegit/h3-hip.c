#!/usr/bin/env bash
# Sample amdgpu PPT / busy / sclk / temp at 10 Hz around an arbitrary command.
#
# Writes:
#   outputs/power/<tag>/trace.csv   t_s,phase,power_w,busy_pct,sclk_mhz,temp_c
#   outputs/power/<tag>/env.txt     git tip, sensors, H3_* env snapshot
#   outputs/power/<tag>/run.log     wrapped command stdout+stderr
#   outputs/power/<tag>/summary.md  from halo_power_summary.py (if present)
#
# Phases in the CSV:
#   idle  — before the command (default 30 s)
#   e2e   — while the command runs
#
# Usage:
#   ./tools/halo_power_trace.sh --tag NAME -- ./h3 ...
#   ./tools/halo_power_trace.sh --tag NAME --idle-sec 30 --hz 10 -- ./h3 ...
#
# Env:
#   H3_POWER_OUT  override output root (default: <repo>/outputs/power)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TAG=""
IDLE_SEC=30
HZ=10
OUT_ROOT="${H3_POWER_OUT:-$ROOT/outputs/power}"

usage() {
    sed -n '2,18p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) TAG="$2"; shift 2 ;;
        --idle-sec) IDLE_SEC="$2"; shift 2 ;;
        --hz) HZ="$2"; shift 2 ;;
        --out) OUT_ROOT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *)
            echo "halo_power_trace: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$TAG" ]]; then
    echo "halo_power_trace: --tag is required" >&2
    exit 2
fi
if [[ $# -lt 1 ]]; then
    echo "halo_power_trace: command required after --" >&2
    exit 2
fi
if ! [[ "$HZ" =~ ^[1-9][0-9]*$ ]]; then
    echo "halo_power_trace: --hz must be a positive integer" >&2
    exit 2
fi

find_hwmon() {
    local d name
    for d in /sys/class/hwmon/hwmon*; do
        [[ -f "$d/name" ]] || continue
        name=$(cat "$d/name" 2>/dev/null || true)
        if [[ "$name" == "amdgpu" && -f "$d/power1_input" ]]; then
            echo "$d"
            return 0
        fi
    done
    return 1
}

find_busy() {
    local f
    for f in /sys/class/drm/card*/device/gpu_busy_percent; do
        [[ -f "$f" ]] || continue
        echo "$f"
        return 0
    done
    return 1
}

HWMON=$(find_hwmon) || {
    echo "halo_power_trace: no amdgpu hwmon with power1_input" >&2
    exit 1
}
BUSY_PATH=$(find_busy) || {
    echo "halo_power_trace: no gpu_busy_percent sysfs node" >&2
    exit 1
}

POWER_PATH="$HWMON/power1_input"
FREQ_PATH=""
TEMP_PATH=""
[[ -f "$HWMON/freq1_input" ]] && FREQ_PATH="$HWMON/freq1_input"
[[ -f "$HWMON/temp1_input" ]] && TEMP_PATH="$HWMON/temp1_input"

OUTDIR="$OUT_ROOT/$TAG"
mkdir -p "$OUTDIR"
CSV="$OUTDIR/trace.csv"
ENVF="$OUTDIR/env.txt"
LOG="$OUTDIR/run.log"
MARKER="$OUTDIR/.sampler_pid"

# Prefer Python for stable interval + µW→W conversion while the job runs.
SAMPLER_PY="$OUTDIR/.sampler.py"
cat > "$SAMPLER_PY" <<'PY'
import os, sys, time

power_path = sys.argv[1]
busy_path = sys.argv[2]
freq_path = sys.argv[3]  # may be ""
temp_path = sys.argv[4]  # may be ""
csv_path = sys.argv[5]
hz = float(sys.argv[6])
phase_path = sys.argv[7]
stop_path = sys.argv[8]
interval = 1.0 / hz
t0 = time.monotonic()

def read_int(path):
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None

def read_phase():
    try:
        with open(phase_path, "r", encoding="utf-8") as f:
            return f.read().strip() or "idle"
    except OSError:
        return "idle"

with open(csv_path, "w", encoding="utf-8") as out:
    out.write("t_s,phase,power_w,busy_pct,sclk_mhz,temp_c\n")
    out.flush()
    next_t = time.monotonic()
    while not os.path.exists(stop_path):
        now = time.monotonic()
        if now < next_t:
            time.sleep(min(0.002, next_t - now))
            continue
        phase = read_phase()
        pw = read_int(power_path)
        busy = read_int(busy_path)
        freq = read_int(freq_path)
        temp = read_int(temp_path)
        power_w = "" if pw is None else f"{pw / 1e6:.6f}"
        busy_s = "" if busy is None else str(busy)
        sclk = "" if freq is None else f"{freq / 1e6:.3f}"
        temp_c = "" if temp is None else f"{temp / 1000.0:.2f}"
        t_s = now - t0
        out.write(f"{t_s:.3f},{phase},{power_w},{busy_s},{sclk},{temp_c}\n")
        out.flush()
        next_t += interval
        # If we fell more than one interval behind, resync.
        if now - next_t > interval:
            next_t = now + interval
PY

PHASE_FILE="$OUTDIR/.phase"
STOP_FILE="$OUTDIR/.stop"
rm -f "$STOP_FILE" "$MARKER"
echo "idle" > "$PHASE_FILE"

{
    echo "tag=$TAG"
    echo "date=$(date -Is)"
    echo "host=$(hostname)"
    echo "git=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "hwmon=$HWMON"
    echo "power_label=$(cat "$HWMON/power1_label" 2>/dev/null || echo unknown)"
    echo "power_path=$POWER_PATH"
    echo "busy_path=$BUSY_PATH"
    echo "freq_path=${FREQ_PATH:-none}"
    echo "temp_path=${TEMP_PATH:-none}"
    echo "idle_sec=$IDLE_SEC"
    echo "hz=$HZ"
    echo "cmdline=$*"
    echo "--- H3_* env ---"
    env | grep -E '^H3_' | sort || true
    echo "--- HIP / ROCm ---"
    echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
    echo "H3_HIP_DEVICE=${H3_HIP_DEVICE:-}"
    command -v hipconfig >/dev/null && hipconfig --version 2>/dev/null || true
} > "$ENVF"

echo "halo_power_trace: sampling ${HZ} Hz → $CSV" >&2
echo "halo_power_trace: idle ${IDLE_SEC}s, then: $*" >&2

python3 "$SAMPLER_PY" \
    "$POWER_PATH" "$BUSY_PATH" "${FREQ_PATH:-}" "${TEMP_PATH:-}" \
    "$CSV" "$HZ" "$PHASE_FILE" "$STOP_FILE" &
SAMPLER_PID=$!
echo "$SAMPLER_PID" > "$MARKER"

cleanup() {
    local ec=$?
    echo "done" > "$PHASE_FILE" 2>/dev/null || true
    touch "$STOP_FILE" 2>/dev/null || true
    if [[ -n "${SAMPLER_PID:-}" ]] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
        # Give the sampler one more tick to flush.
        sleep 0.15
        kill "$SAMPLER_PID" 2>/dev/null || true
        wait "$SAMPLER_PID" 2>/dev/null || true
    fi
    rm -f "$MARKER" "$STOP_FILE" "$PHASE_FILE" "$SAMPLER_PY"
    return "$ec"
}
trap cleanup EXIT INT TERM

sleep "$IDLE_SEC"
echo "e2e" > "$PHASE_FILE"
set +e
"$@" > "$LOG" 2>&1
CMD_EC=$?
set -e
echo "done" > "$PHASE_FILE"
touch "$STOP_FILE"
sleep 0.2
if kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
fi
SAMPLER_PID=""
trap - EXIT INT TERM
rm -f "$MARKER" "$STOP_FILE" "$PHASE_FILE" "$SAMPLER_PY"

SUMMARY_PY="$ROOT/tools/halo_power_summary.py"
if [[ -f "$SUMMARY_PY" ]]; then
    python3 "$SUMMARY_PY" "$CSV" --out "$OUTDIR/summary.md" --json "$OUTDIR/summary.json" \
        --busy-pct 80 --env "$ENVF" --exit-code "$CMD_EC" || true
fi

echo "halo_power_trace: exit=$CMD_EC csv=$CSV log=$LOG" >&2
exit "$CMD_EC"
