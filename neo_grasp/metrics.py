"""Scoring is the only consumer of Daily cue labels in continuous replay."""
import numpy as np


def history_correct(scores, segment, length=40):
    """Subtract the previous 10 s at 4 Hz, excluding the current score."""
    scores = np.asarray(scores, dtype=float)
    if length < 1 or scores.ndim != 1 or len(scores) != len(segment):
        raise ValueError("Invalid history length or frame alignment")
    out = scores.copy()
    bounds = np.r_[0, np.flatnonzero(np.diff(segment)) + 1, len(scores)]
    for a, b in zip(bounds, bounds[1:]):
        i = np.arange(b - a)
        low = np.maximum(i - length, 0)
        cumulative = np.r_[0., scores[a:b].cumsum()]
        out[a:b] -= (cumulative[i] - cumulative[low]) / np.maximum(i - low, 1)
    return out


def evaluate(scores, cue):
    """Weight each cue equally within a person. Even cue IDs denote flex."""
    scores, cue = np.asarray(scores), np.asarray(cue)
    if scores.ndim != 1 or scores.shape != cue.shape or not np.isfinite(scores).all():
        raise ValueError("Need one finite score per window")
    valid = cue >= 0
    z, ids = scores[valid], cue[valid]
    labels, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    if not len(labels) or not np.array_equal(labels[::2] + 1, labels[1::2]) or labels[0] % 2:
        raise ValueError("Need matched flex and rest cues")
    w = 1.0 / counts[inverse]
    pos = ids % 2 == 0
    flex = np.average(z[pos] >= 0, weights=w[pos])
    rest = np.average(z[~pos] < 0, weights=w[~pos])
    # Sum positive-negative pair weights by ascending score. Ties count as half.
    _, group = np.unique(z, return_inverse=True)
    positive = np.bincount(group, weights=w*pos)
    negative = np.bincount(group, weights=w*~pos)
    auc = positive @ (negative.cumsum() - .5*negative) / (positive.sum()*negative.sum())
    return np.array([auc, (flex+rest)/2])
