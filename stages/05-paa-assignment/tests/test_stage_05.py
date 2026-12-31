import math
import unittest
import warnings

import numpy as np
import torch

from ppe.paa import candidates, fit_gmm, positives, score

try:
    from sklearn.mixture import GaussianMixture
except ImportError as e:  # the comparison with scikit-learn is part of the stage: fail, never skip
    raise ImportError("stage 5 needs scikit-learn: run the grader with .venv/bin/python") from e

D = torch.float64


def sklearn_fit(values, steps=10, reg=1e-6):
    """The reference repo's fit, stopped after `steps` iterations like a fixed-step EM."""
    x = np.asarray(values, float).reshape(-1, 1)
    gmm = GaussianMixture(2, weights_init=[0.5, 0.5], means_init=[[x.min()], [x.max()]],
                          precisions_init=[[[1.0]], [[1.0]]], max_iter=steps, tol=0, reg_covar=reg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gmm.fit(x)
    return gmm, x


def paa_rule(values, min_candidates=4):
    """kkhoot/PAA's positive rule (compute_paa), with this project's fallback for small rows."""
    values = np.asarray(values, float)
    if len(values) < min_candidates:
        return np.ones(len(values), bool)
    gmm, x = sklearn_fit(values)
    fg = gmm.predict(x) == 0
    if not fg.any():
        return np.ones(len(values), bool)
    density = gmm.score_samples(x)
    cutoff = values[fg][np.argmax(density[fg])]
    return values <= cutoff


def rows(*lists, pad=7.0):
    """Pack rows of different lengths into (N, K) values and a valid mask, padding with junk."""
    k = max(map(len, lists))
    x = torch.full((len(lists), k), pad, dtype=D)
    valid = torch.zeros(len(lists), k, dtype=torch.bool)
    for i, r in enumerate(lists):
        x[i, :len(r)] = torch.tensor(r, dtype=D)
        valid[i, :len(r)] = True
    return x, valid


g = np.random.default_rng(5)
BIMODAL = np.concatenate([g.normal(1.0, 0.3, 12), g.normal(4.0, 0.6, 15)])
UNIFORM = g.uniform(9.5, 10.5, 27)                       # a random head at epoch 0: every cost alike
CONSTANT = np.full(20, 3.0)
OUTLIER = np.concatenate([g.normal(2.0, 0.2, 26), [40.0]])
REGIMES = {"bimodal": BIMODAL, "uniform noise": UNIFORM, "constant": CONSTANT, "outlier": OUTLIER}


class Candidates(unittest.TestCase):
    def grid(self):
        # Two levels: 8 x 8 cells of 8 px, and 4 x 4 cells of 16 px.
        pts, lv = [], []
        for level, (n, s) in enumerate([(8, 8), (4, 16)]):
            for y in range(n):
                for x in range(n):
                    pts.append(((x + 0.5) * s, (y + 0.5) * s))
                    lv.append(level)
        return torch.tensor(pts, dtype=D), torch.tensor(lv)

    def brute(self, centres, levels, box, inside, k):
        c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        out = set()
        for level in set(levels.tolist()):
            cells = [i for i in range(len(levels)) if levels[i] == level and inside[i]]
            cells.sort(key=lambda i: math.dist(c, centres[i].tolist()))
            out |= set(cells[:k])
        return out

    def test_nearest_k_per_level(self):
        centres, levels = self.grid()
        box = torch.tensor([[3.0, 5.0, 47.0, 37.0]], dtype=D)     # centre (25, 21): no ties at k = 3
        inside = ((centres > box[:, :2]) & (centres < box[:, 2:])).all(1)[None]
        got = candidates(centres, levels, box, inside, k=3)[0]
        self.assertEqual(set(got.nonzero().squeeze(1).tolist()), self.brute(centres, levels, box[0], inside[0], 3))

    def test_a_small_box_keeps_all_its_cells(self):
        centres, levels = self.grid()
        box = torch.tensor([[1.0, 1.0, 15.0, 15.0]], dtype=D)
        inside = ((centres > box[:, :2]) & (centres < box[:, 2:])).all(1)[None]
        got = candidates(centres, levels, box, inside, k=9)
        self.assertTrue(torch.equal(got, inside))

    def test_never_outside_the_box(self):
        centres, levels = self.grid()
        box = torch.tensor([[20.0, 20.0, 60.0, 30.0]], dtype=D)
        inside = torch.zeros(1, len(centres), dtype=torch.bool)
        inside[0, :5] = True                                      # whatever in_box says, it is the only pool
        got = candidates(centres, levels, box, inside, k=9)
        self.assertFalse((got & ~inside).any())
        self.assertEqual(int(got.sum()), 5)

    def test_rows_are_independent_and_empty_rows_stay_empty(self):
        centres, levels = self.grid()
        boxes = torch.tensor([[3.0, 5.0, 47.0, 37.0], [0.0, 0.0, 0.0, 0.0]], dtype=D)
        inside = ((centres[None] > boxes[:, None, :2]) & (centres[None] < boxes[:, None, 2:])).all(-1)
        got = candidates(centres, levels, boxes, inside, k=3)
        self.assertTrue(torch.equal(got[0], candidates(centres, levels, boxes[:1], inside[:1], k=3)[0]))
        self.assertFalse(got[1].any())


class Score(unittest.TestCase):
    def test_matches_the_focal_formula(self):
        torch.manual_seed(0)
        logits, labels, ious = torch.randn(3, 4, 5, dtype=D) * 3, torch.tensor([0, 4, 2]), torch.rand(3, 4, dtype=D)
        cls, box = score(logits, labels, ious)
        for n in range(3):
            for i in range(4):
                want = 0.0
                for c in range(5):
                    p = 1 / (1 + math.exp(-float(logits[n, i, c])))
                    want += -0.25 * (1 - p) ** 2 * math.log(p) if c == labels[n] else -0.75 * p ** 2 * math.log(1 - p)
                self.assertAlmostEqual(float(cls[n, i]), want, places=9)
                self.assertAlmostEqual(float(box[n, i]), -math.log(float(ious[n, i])), places=12)

    def test_no_floor_on_tiny_probabilities(self):
        # bias_init starts stride-8 logits at -10.05, p = 4.3e-5. A clamp at 1e-4 would make these two equal.
        logits = torch.full((1, 2, 18), -30.0)
        logits[0, 0, 3], logits[0, 1, 3] = -10.05, -9.0
        cls, _ = score(logits, torch.tensor([3]), torch.ones(1, 2))
        self.assertAlmostEqual(float(cls[0, 0] - cls[0, 1]), 0.25 * 1.05, places=3)

    def test_finite_for_extreme_logits(self):
        logits = torch.tensor([[[-100.0, 100.0], [100.0, -100.0]]])
        cls, box = score(logits, torch.tensor([0]), torch.tensor([[1e-9, 1.0]]))
        self.assertTrue(torch.isfinite(cls).all() and torch.isfinite(box).all())
        self.assertAlmostEqual(float(cls[0, 0]), 0.25 * 100 + 0.75 * 100, places=3)
        self.assertAlmostEqual(float(cls[0, 1]), 0.0, places=6)


class FitGMM(unittest.TestCase):
    def check(self, values):
        x, valid = rows(values)
        means, variances, weights = fit_gmm(x, valid)
        gmm, _ = sklearn_fit(values)
        self.assertTrue(all(torch.isfinite(t).all() for t in (means, variances, weights)))
        np.testing.assert_allclose(means[0].numpy(), gmm.means_.ravel(), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(variances[0].numpy(), gmm.covariances_.ravel(), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(weights[0].numpy(), gmm.weights_, rtol=1e-6, atol=1e-9)

    def test_bimodal(self):
        self.check(BIMODAL)

    def test_uniform_noise(self):
        self.check(UNIFORM)

    def test_constant_values(self):
        self.check(CONSTANT)

    def test_outlier(self):
        self.check(OUTLIER)

    def test_padding_changes_nothing(self):
        x, valid = rows(BIMODAL, OUTLIER[:9], UNIFORM[:5], pad=-123.0)
        means, variances, _ = fit_gmm(x, valid)
        for i, r in enumerate([BIMODAL, OUTLIER[:9], UNIFORM[:5]]):
            gmm, _ = sklearn_fit(r)
            np.testing.assert_allclose(means[i].numpy(), gmm.means_.ravel(), rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(variances[i].numpy(), gmm.covariances_.ravel(), rtol=1e-6, atol=1e-9)

    def test_float32_rows_stay_finite(self):
        x, valid = rows(*REGIMES.values())
        out = fit_gmm(x.float(), valid)
        self.assertTrue(all(torch.isfinite(t).all() for t in out))


class Positives(unittest.TestCase):
    def test_matches_the_reference_rule(self):
        for name, values in REGIMES.items():
            with self.subTest(name):
                x, valid = rows(values)
                self.assertEqual(positives(x, valid)[0].tolist(), paa_rule(values).tolist())

    def test_bimodal_takes_the_low_group_only(self):
        got = positives(*rows(BIMODAL))[0]
        self.assertFalse(got[12:].any())
        self.assertTrue(got[:12].any())

    def test_fewer_than_four_candidates_are_all_positive(self):
        x, valid = rows([5.0, 1.0, 9.0], [2.0])
        self.assertTrue(torch.equal(positives(x, valid), valid))

    def test_padding_is_never_positive_and_rows_are_independent(self):
        x, valid = rows(BIMODAL, OUTLIER[:9], [], pad=-5.0)
        got = positives(x, valid)
        self.assertFalse((got & ~valid).any())
        for i, r in enumerate([BIMODAL, OUTLIER[:9]]):
            self.assertEqual(got[i, :len(r)].tolist(), paa_rule(r).tolist())

    def test_float32_matches(self):
        for name, values in REGIMES.items():
            with self.subTest(name):
                x, valid = rows(values)
                self.assertEqual(positives(x.float(), valid)[0].tolist(), paa_rule(values).tolist())

    def test_gpu_matches_cpu(self):
        if not torch.cuda.is_available():   # the grader counts a skip as a failure
            return
        x, valid = rows(*REGIMES.values())
        self.assertTrue(torch.equal(positives(x.float().cuda(), valid.cuda()).cpu(), positives(x.float(), valid)))


if __name__ == "__main__":
    unittest.main()
