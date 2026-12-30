"""Regression checks with signals generated at runtime."""
import unittest

import numpy as np

from neo_grasp.demo import recording
from neo_grasp.features import spectral
from neo_grasp.metrics import evaluate, history_correct
from neo_grasp.models import Ridge, moments
from neo_grasp.signals import Recording, cue_windows, prepare, replay_grid


class ScoreTests(unittest.TestCase):
    def test_prompt_weighted_ranking_and_threshold(self):
        # Each positive cue gets total weight one, regardless of duration.
        cue = np.array([0, 0, 0, 1, 2, 3])
        z = np.array([2., 2., 2., 1., -1., -1.])
        # Positive -1 ties one negative and loses to the other.
        np.testing.assert_allclose(evaluate(z, cue), [.625, .5])
        np.testing.assert_allclose(evaluate(np.r_[99., z], np.r_[-1, cue]), [.625, .5])

    def test_unpaired_input_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([1., -1., 2.], np.array([0, 1, 2]))

    def test_history_uses_exactly_40_prior_frames_and_resets(self):
        z = np.arange(60, dtype=float)
        segment = np.r_[np.zeros(50), np.ones(10)]
        h = history_correct(z, segment)
        self.assertEqual(h[45], 45 - np.mean(z[5:45]))
        self.assertEqual(h[50], 50)
        self.assertEqual(h[51], 1)
        z[48:] += 500
        np.testing.assert_array_equal(history_correct(z, segment)[:48], h[:48])


class WindowTests(unittest.TestCase):
    def test_label_is_for_the_end_of_the_window(self):
        x = np.arange(8*5000).reshape(8, 5000)
        frames, labels, runs = replay_grid([(0, 10000, x)], np.array([3000, 6000]),
                                           np.array([True, True]))
        self.assertEqual(labels[0], -1)
        self.assertEqual(labels[12], 0)
        self.assertEqual(labels[13], 1)
        np.testing.assert_array_equal(frames[12, :, 125:], frames[13, :, :-125])
        np.testing.assert_array_equal(runs, 0)

    def test_gap_rejects_both_members_of_a_pair(self):
        x = np.random.default_rng(11).normal(size=(8, 20000))
        x[:, 5400:5500] = 0
        rec = Recording(x, np.array([3000, 7000, 11000, 15000]))
        parts, valid, fixed, ends = cue_windows(rec)
        np.testing.assert_array_equal(valid, [False, False, True, True])
        np.testing.assert_array_equal(ends, [14000, 18000])
        self.assertEqual(fixed.shape, (2, 8, 500))
        _, cue, runs = replay_grid(parts, rec.onsets, valid)
        self.assertEqual(set(cue), {-1, 2, 3})
        self.assertEqual(len(np.unique(runs)), 2)

    def test_calibration_prefix_ignores_later_signal(self):
        rng = np.random.default_rng(12)
        cal = recording(rng, 3, .4)
        daily = recording(rng, 2, .4)
        first = prepare([cal], daily, [1])
        cal.volts[:, cal.onsets[1]+3000:] *= 100
        daily.volts *= .1
        second = prepare([cal], daily, [1])
        np.testing.assert_array_equal(first.scales[1], second.scales[1])
        np.testing.assert_array_equal(first.calibration[:2], second.calibration[:2])
        self.assertFalse(np.array_equal(first.scales["full"], second.scales["full"]))

    def test_source_count_and_adaptation(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(10, 8, 500))
        features = spectral(x)
        self.assertEqual(features["cov"].shape, (10, 224))
        self.assertEqual(features["power"].shape, (10, 64))
        v = features["power"].astype(float)
        model = Ridge.fit([moments(v[:4]), moments(v[4:])])
        np.testing.assert_allclose(model.mean, (v[:4].mean(0) + v[4:].mean(0))/2)
        self.assertTrue(np.isfinite(model.score(v, v[:2])).all())


if __name__ == "__main__":
    unittest.main()
