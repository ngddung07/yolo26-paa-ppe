import random
import unittest

import numpy as np

from plumbing.checks import check_split
from plumbing.labels import video
from plumbing.stats import wilcoxon
from ppe.experiment import bootstrap_interval, make_split

SIZES = {"cam_a": 5, "cam_b": 4, "cam_c": 6, "cam_d": 20}
FRAMES = [f"{v}_{k}.png" for v, n in SIZES.items() for k in range(n)]
FOLD = ["cam_a", "cam_b"]


class MakeSplit(unittest.TestCase):
    def setUp(self):
        self.s = make_split(FRAMES, FOLD, 0)

    def test_sizes(self):
        # Fold videos have 5 and 4 frames: the seen half gets 2 + 2, the test half 3 + 2. The other videos have 26.
        self.assertEqual({k: len(v) for k, v in self.s.items()}, {"a_train": 26, "b_train": 26, "test": 5})

    def test_passes_the_run_checks(self):
        check_split(self.s, FOLD)

    def test_a_uses_every_frame_of_the_other_videos(self):
        self.assertEqual(set(self.s["a_train"]), {f for f in FRAMES if video(f) not in FOLD})

    def test_every_fold_frame_is_in_the_seen_or_test_half(self):
        seen = {f for f in self.s["b_train"] if video(f) in FOLD}
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen | set(self.s["test"]), {f for f in FRAMES if video(f) in FOLD})

    def test_each_video_is_halved_on_its_own(self):
        # cam_a and cam_c have 5 and 6 frames: the seen halves are 2 and 3. Pooling all 11 frames would not ensure that.
        for seed in range(10):
            s = make_split(FRAMES, ["cam_a", "cam_c"], seed)
            seen = [video(f) for f in s["b_train"]]
            with self.subTest(seed=seed):
                self.assertEqual((seen.count("cam_a"), seen.count("cam_c")), (2, 3))

    def test_same_seed_same_split_even_if_the_input_is_shuffled(self):
        shuffled = random.Random(1).sample(FRAMES, len(FRAMES))
        self.assertEqual({k: sorted(v) for k, v in make_split(shuffled, FOLD[::-1], 0).items()},
                         {k: sorted(v) for k, v in self.s.items()})

    def test_the_halves_are_random(self):
        tests = {tuple(sorted(make_split(FRAMES, FOLD, s)["test"])) for s in range(8)}
        self.assertGreater(len(tests), 1)

    def test_the_sample_of_other_videos_is_random(self):
        dropped = {tuple(sorted(set(FRAMES[9:]) - set(make_split(FRAMES, FOLD, s)["b_train"]))) for s in range(8)}
        self.assertGreater(len(dropped), 1)


class Interval(unittest.TestCase):
    def test_mean_is_the_plain_mean(self):
        self.assertAlmostEqual(bootstrap_interval([-0.10, -0.02, 0.0, -0.04], 200, 0)[0], -0.04)

    def test_matches_theory_on_many_videos(self):
        d = np.random.default_rng(3).normal(-0.05, 0.1, 400)
        mean, low, high = bootstrap_interval(d, 4000, 0)
        half = 1.96 * d.std() / 20
        self.assertAlmostEqual(low, mean - half, delta=0.0012)
        self.assertAlmostEqual(high, mean + half, delta=0.0012)

    def test_identical_differences_have_no_width(self):
        np.testing.assert_allclose(bootstrap_interval([0.2] * 6, 100, 0), [0.2] * 3)

    def test_same_seed_same_interval(self):
        d = [0.1, -0.3, 0.2, 0.05, -0.12]
        self.assertEqual(tuple(bootstrap_interval(d, 500, 7)), tuple(bootstrap_interval(d, 500, 7)))


class SuppliedChecks(unittest.TestCase):
    def test_bad_splits_are_refused(self):
        good = make_split(FRAMES, FOLD, 0)
        extra = good["a_train"][0]
        bad = {
            "A sees a test video": {**good, "a_train": good["a_train"][1:] + ["cam_a_99.png"]},
            "a test frame is trained on": {**good, "b_train": good["b_train"][1:] + good["test"][:1]},
            "sizes differ": {**good, "a_train": good["a_train"][1:]},
            "a frame repeats": {**good, "a_train": good["a_train"][1:-1] + [extra, extra]},
        }
        for name, split in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                check_split(split, FOLD)

    def test_wilcoxon(self):
        self.assertAlmostEqual(wilcoxon([1, 2, 3, 4, 5]), 2 / 32)       # every sign the same
        self.assertEqual(wilcoxon([1, -1, 2, -2]), 1.0)
        self.assertEqual(wilcoxon([0, 0]), 1.0)
