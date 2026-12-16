#!/usr/bin/env python3
"""Compare MP4s against a reference: video PSNR / SSIM and audio SNR.

    tools/av_compare.py REFERENCE.mp4 CANDIDATE.mp4 [CANDIDATE.mp4 ...]

Video uses FFmpeg's psnr and ssim filters on the decoded frames. Audio is
decoded to 48 kHz stereo float32 and compared sample by sample:
SNR = 10 log10(sum(ref^2) / sum((cand - ref)^2)). Both go through the same
AAC decode, so identical bitstreams give inf. Generated audio that drifts in
phase scores a low SNR even when it sounds the same, so the log-spectral
distance (mean per-frame RMS of the dB power difference, 2048-point STFT,
lower is closer) is printed too when numpy is importable. Set H3_FFMPEG to
pick the binary.
"""

import array
import math
import os
import re
import subprocess
import sys

FFMPEG = os.environ.get("H3_FFMPEG", "ffmpeg")


def video_metrics(reference, candidate):
    def run(filter_name, pattern):
        out = subprocess.run(
            [FFMPEG, "-nostdin", "-i", candidate, "-i", reference, "-lavfi",
             f"[0:v][1:v]{filter_name}", "-f", "null", "-"],
            capture_output=True, text=True).stderr
        match = re.search(pattern, out)
        return float(match.group(1)) if match else float("nan")
    return (run("psnr", r"average:([0-9.]+|inf)"),
            run("ssim", r"All:([0-9.]+)"))


def audio_samples(path):
    raw = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
         "-f", "f32le", "-ac", "2", "-ar", "48000", "-"],
        capture_output=True, check=True).stdout
    samples = array.array("f")
    samples.frombytes(raw[:len(raw) - len(raw) % 4])
    return samples


def audio_snr(reference, candidate):
    try:
        ref, cand = audio_samples(reference), audio_samples(candidate)
    except subprocess.CalledProcessError:
        return float("nan")
    count = min(len(ref), len(cand))
    if not count:
        return float("nan")
    signal = sum(x * x for x in ref[:count])
    noise = sum((cand[i] - ref[i]) ** 2 for i in range(count))
    if noise == 0.0:
        return float("inf")
    return 10.0 * math.log10(signal / noise) if signal > 0 else float("nan")


def audio_lsd(reference, candidate):
    """Log-spectral distance in dB (lower is closer); needs numpy."""
    try:
        import numpy as np
    except ImportError:
        return float("nan")
    try:
        ref = np.frombuffer(audio_samples(reference).tobytes(), np.float32)
        cand = np.frombuffer(audio_samples(candidate).tobytes(), np.float32)
    except subprocess.CalledProcessError:
        return float("nan")
    count = min(len(ref), len(cand)) // 2 * 2
    if count < 4096:
        return float("nan")
    ref = ref[:count].reshape(-1, 2).mean(axis=1)
    cand = cand[:count].reshape(-1, 2).mean(axis=1)
    size, hop = 2048, 512
    window = np.hanning(size).astype(np.float32)

    def power_db(signal):
        frames = np.lib.stride_tricks.sliding_window_view(
            signal, size)[::hop] * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        return 10.0 * np.log10(power + 1e-10)

    diff = power_db(ref) - power_db(cand)
    return float(np.mean(np.sqrt(np.mean(diff * diff, axis=1))))


def main():
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    reference = sys.argv[1]
    print("| file | video PSNR dB | SSIM | audio SNR dB | audio LSD dB |")
    print("|---|---:|---:|---:|---:|")
    for candidate in sys.argv[2:]:
        psnr, ssim = video_metrics(reference, candidate)
        snr = audio_snr(reference, candidate)
        lsd = audio_lsd(reference, candidate)
        print(f"| {os.path.basename(candidate)} | {psnr:.2f} | {ssim:.3f} | "
              f"{snr:.2f} | {lsd:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
