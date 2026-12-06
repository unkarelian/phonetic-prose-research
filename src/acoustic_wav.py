#!/usr/bin/env python3
"""Objective acoustic prosody extractor for TTS WAV audio using Praat (parselmouth).

Extracts pitch expressiveness (F0 semitone SD/IQR), pause-interval rhythm (pause nPVI/CV),
spoken breath-group duration variability (speech-chunk nPVI/CV), and intensity dynamics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import parselmouth


def _npvi(seq: List[float]) -> float:
    if len(seq) < 2:
        return 0.0
    vals = []
    for a, b in zip(seq[:-1], seq[1:]):
        m = (a + b) / 2.0
        if m > 0:
            vals.append(abs(a - b) / m)
    return 100.0 * float(np.mean(vals)) if vals else 0.0


def _cv(seq: List[float]) -> float:
    if len(seq) < 2:
        return 0.0
    arr = np.asarray(seq, dtype=float)
    mu = float(np.mean(arr))
    return float(np.std(arr) / mu) if mu > 0 else 0.0


def analyze_wav(wav_path: str | Path, silence_rel_db: float = -22.0, min_pause_s: float = 0.14) -> Dict[str, float]:
    snd = parselmouth.Sound(str(wav_path))
    dur = float(snd.get_total_duration())

    # Pitch (F0) in semitones relative to median voiced F0
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=320.0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    if len(voiced) > 10:
        med_f0 = float(np.median(voiced))
        st = 12.0 * np.log2(voiced / med_f0)
        f0_sd_st = float(np.std(st))
        f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
        f0_p95_p05_st = float(np.percentile(st, 95) - np.percentile(st, 5))
    else:
        med_f0 = f0_sd_st = f0_iqr_st = f0_p95_p05_st = 0.0

    # Intensity envelope for speech vs pause segmentation
    intensity = snd.to_intensity(time_step=0.01, minimum_pitch=75.0)
    vals = intensity.values[0]
    dt = float(intensity.dx)
    peak_db = float(np.percentile(vals, 95))
    thresh = peak_db + silence_rel_db
    is_speech = vals > thresh

    # Extract contiguous speech chunks & silent pauses (ignoring leading/trailing silence)
    speech_durs: List[float] = []
    pause_durs: List[float] = []
    i = 0
    n = len(is_speech)
    while i < n and not is_speech[i]:
        i += 1
    end = n - 1
    while end > i and not is_speech[end]:
        end -= 1
    while i <= end:
        cur = is_speech[i]
        j = i
        while j <= end and is_speech[j] == cur:
            j += 1
        seg_dur = (j - i) * dt
        if cur:
            if seg_dur >= 0.08:
                speech_durs.append(seg_dur)
        else:
            if seg_dur >= min_pause_s:
                pause_durs.append(seg_dur)
        i = j

    # Merge speech chunks split only by micro-gaps (< min_pause_s)
    # Better: compute speech-breath intervals strictly between pauses >= min_pause_s
    breath_durs: List[float] = []
    acc = 0.0
    i = 0
    while i < n and not is_speech[i]:
        i += 1
    while i <= end:
        cur = is_speech[i]
        j = i
        while j <= end and is_speech[j] == cur:
            j += 1
        seg_dur = (j - i) * dt
        if cur:
            acc += seg_dur
        else:
            if seg_dur >= min_pause_s:
                if acc >= 0.15:
                    breath_durs.append(acc)
                acc = 0.0
            else:
                acc += seg_dur
        i = j
    if acc >= 0.15:
        breath_durs.append(acc)

    voiced_vals = vals[is_speech]
    int_sd_db = float(np.std(voiced_vals)) if len(voiced_vals) > 10 else 0.0
    total_speech_s = float(sum(speech_durs))

    return {
        "duration_s": dur,
        "speech_ratio": total_speech_s / max(1e-6, dur),
        "f0_median_hz": med_f0,
        "f0_sd_semitones": f0_sd_st,
        "f0_iqr_semitones": f0_iqr_st,
        "f0_range90_semitones": f0_p95_p05_st,
        "intensity_sd_db": int_sd_db,
        "pause_count_per_min": 60.0 * len(pause_durs) / max(1e-6, dur),
        "pause_dur_mean_s": float(np.mean(pause_durs)) if pause_durs else 0.0,
        "pause_dur_cv": _cv(pause_durs),
        "pause_dur_npvi": _npvi(pause_durs),
        "breath_dur_mean_s": float(np.mean(breath_durs)) if breath_durs else 0.0,
        "breath_dur_cv": _cv(breath_durs),
        "breath_dur_npvi": _npvi(breath_durs),
        "n_breaths": float(len(breath_durs)),
    }


if __name__ == "__main__":
    import json, sys
    for p in sys.argv[1:]:
        print(p, json.dumps(analyze_wav(p), indent=2))
