"""A synthetic software check. No attempt to simulate realistic decoding accuracy."""
import numpy as np

from .signals import Recording, prepare


def recording(rng, pairs, gain):
    # Irregular durations prevent the demo from requiring a fixed cue schedule.
    times = 3000 + np.cumsum(np.r_[0, rng.integers(4100, 6000, 2*pairs-1)])
    volts = rng.normal(size=(8, times[-1] + 5000))
    for i, (start, end) in enumerate(zip(times, np.r_[times[1:], volts.shape[1]])):
        t = np.arange(end-start) / 1000
        freq = 68 if i % 2 == 0 else 24
        envelope = np.clip((t - .3) * 2, 0, 1)
        volts[:3, start:end] += gain * envelope * np.sin(2*np.pi*freq*t)
    return Recording(volts * 1e-6, times)


def demo():
    rng = np.random.default_rng(42)
    return {i: prepare([recording(rng, 6, gain)], recording(rng, 4, gain), [0, 5])
            for i, gain in enumerate([.32, .44, .36, .29])}
