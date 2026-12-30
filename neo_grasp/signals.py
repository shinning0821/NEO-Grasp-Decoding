"""One-second windows on a causal 500 Hz signal, with times in 1 kHz samples."""
from dataclasses import dataclass

import numpy as np
from scipy import signal

CHANNELS = [f"CH{i:03d}" for i in range(1, 9)]
STEP = 250


@dataclass
class Recording:
    volts: np.ndarray
    onsets: np.ndarray  # alternating flex/rest, in ms relative to this file


@dataclass
class Subject:
    calibration: np.ndarray
    scales: dict
    fixed: np.ndarray
    stream: np.ndarray
    cue: np.ndarray  # local cue index or -1 for unscored frames
    segment: np.ndarray


def sections():
    high = signal.butter(3, 0.5, fs=1000, btype="highpass", output="sos")
    cuts = [signal.tf2sos(*signal.iirnotch(f, Q=30, fs=1000))
            for f in (50, 60, 100, 120, 150, 180, 200)]
    low = signal.cheby1(10, 0.2, 200, fs=1000, btype="lowpass", output="sos")
    return np.concatenate([high, *cuts, low])


def filtered_segments(volts):
    """Exclude shared constant runs >=50 ms. Restart filter state at every gap."""
    if volts.ndim != 2 or volts.shape[0] != 8 or not np.isfinite(volts).all():
        raise ValueError("Expected eight finite channels in volts")
    same = (volts[:, 1:] == volts[:, :-1]).all(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, same, False])).reshape(-1, 2)
    gaps = [(a, b + 1) for a, b in edges if b + 1 - a >= 50]
    sos = sections()
    zi = signal.sosfilt_zi(sos)[:, None, :]
    start = 0
    for end, following in [*gaps, (volts.shape[1], None)]:
        if end > start:
            data = volts[:, start:end]
            filtered, _ = signal.sosfilt(sos, data, axis=1, zi=zi * data[None, :, :1])
            yield start, end, filtered[:, ::2]
        start = following


def cue_windows(rec):
    """Keep a whole pair only if both +2 to +3 s windows are clean."""
    times = rec.onsets
    if (times.ndim != 1 or not len(times) or len(times) % 2 or
            not np.issubdtype(times.dtype, np.integer) or times[0] < 0 or
            times[-1] >= rec.volts.shape[1] or np.any(np.diff(times) < 3000)):
        raise ValueError("Expected alternating cue pairs at least three seconds apart")
    segments = list(filtered_segments(rec.volts))
    valid = np.zeros(len(times), dtype=bool)
    windows = np.empty((len(times), 8, 500))
    ends = np.zeros(len(times), dtype=int)
    for start, stop, data in segments:
        end = times + 3000 - (times + 3000 - start) % 2
        use = (end >= start + 3000) & (end <= stop)
        for j in np.flatnonzero(use):
            k = (end[j] - start) // 2
            windows[j] = data[:, k-500:k]
        valid |= use
        ends[use] = end[use]
    valid = valid.reshape(-1, 2).all(axis=1).repeat(2)
    return segments, valid, windows[valid], ends[valid]


def replay_grid(segments, onsets, valid):
    """Compute the clock first. An exact cue boundary belongs to the preceding window."""
    frames, labels, runs = [], [], []
    for run, (start, stop, data) in enumerate(segments):
        first = ((start + 3000 + STEP - 1) // STEP) * STEP
        end = np.arange(first, stop + 1, STEP)
        end -= (end - start) % 2
        if not len(end):
            continue
        index = ((end - start) // 2)[:, None] - 500 + np.arange(500)
        frames.append(data[:, index].transpose(1, 0, 2))
        cue = np.searchsorted(onsets, end, side="left") - 1
        labels.append(np.where((cue >= 0) & valid[cue], cue, -1))
        runs.append(np.full(len(end), run))
    if not frames or not np.array_equal(np.unique(np.concatenate(labels)[np.concatenate(labels) >= 0]),
                                        np.flatnonzero(valid)):
        raise ValueError("Missing replay coverage for one or more valid cues")
    return np.concatenate(frames), np.concatenate(labels), np.concatenate(runs)


def scale_from(segments, windows, cutoff):
    # k-shot statistics end at the last available calibration window, even within a file.
    pieces = []
    for order, start, data in segments:
        if cutoff is not None:
            last, end = cutoff
            if order > last:
                continue
            if order == last:
                data = data[:, :max(0, (end-start)//2)]
        if data.shape[1] > 1000:
            pieces.append(data[:, 1000:])
    lo, mid, hi = np.quantile(np.concatenate(pieces, axis=1), [.25, .5, .75], axis=1)
    if np.any(hi <= lo):
        raise ValueError("Calibration channel has zero interquartile range")
    z = np.clip((windows - mid[:, None]) / (hi-lo)[:, None], -20, 20).astype("float32")
    norm = np.linalg.norm((z - z.mean(1, keepdims=True)).astype(float))
    if norm == 0:
        raise ValueError("No contrast between channels")
    return np.r_[mid, hi-lo, np.linalg.norm(z.astype(float)) / norm]


def normalize(x, scale):
    z = np.clip((x - scale[:8, None]) / scale[8:16, None], -20, 20).astype("float32")
    return (z - z.mean(1, keepdims=True)) * np.float32(scale[16])


def prepare(calibration, daily, budgets):
    blocks, samples, ends = [], [], []
    for order, rec in enumerate(calibration):
        parts, _, fixed, t = cue_windows(rec)
        blocks.extend((order, a, x) for a, _, x in parts)
        samples.append(fixed)
        ends.extend((order, end) for end in t)
    if not ends or len(ends) < 2 * max(budgets, default=0):
        raise ValueError("Insufficient valid calibration pairs for requested budgets")
    train = np.concatenate(samples)
    scales = {"full": scale_from(blocks, train, None)}
    for k in budgets:
        if k > 0:
            scales[k] = scale_from(blocks, train[:2*k], ends[2*k-1])
    segments, valid, fixed, _ = cue_windows(daily)
    if not len(fixed):
        raise ValueError("No valid daily cue pairs")
    return Subject(train, scales, fixed, *replay_grid(segments, daily.onsets, valid))
