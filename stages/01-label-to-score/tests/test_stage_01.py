import unittest

import numpy as np

from plumbing.labels import from_yolo, to_yolo
from ppe.scoring import average_precision, match

HALF = [0.5]


class Match(unittest.TestCase):
    def test_lesson_example(self):
        hits = match(np.array([[0.8, 0.6], [0.7, 0.2]]), HALF)
        np.testing.assert_array_equal(hits, [[True, False]])

    def test_falls_back_to_a_free_box(self):
        hits = match(np.array([[0.9, 0.1], [0.8, 0.55]]), HALF)
        np.testing.assert_array_equal(hits, [[True, True]])

    def test_each_threshold_is_matched_separately(self):
        # At 0.5 detection 0 takes box 0. At 0.75 it fails, so box 0 stays free for detection 1.
        hits = match(np.array([[0.6], [0.8]]), [0.5, 0.75])
        np.testing.assert_array_equal(hits, [[True, False], [False, True]])

    def test_iou_equal_to_threshold_counts(self):
        self.assertTrue(match(np.array([[0.5]]), HALF)[0, 0])

    def test_no_labelled_boxes(self):
        hits = match(np.zeros((3, 0)), [0.5, 0.75])
        self.assertEqual(hits.shape, (2, 3))
        self.assertFalse(hits.any())

    def test_does_not_change_its_input(self):
        ious = np.array([[0.8, 0.6], [0.7, 0.2]])
        match(ious, HALF)
        np.testing.assert_array_equal(ious, [[0.8, 0.6], [0.7, 0.2]])


class AveragePrecision(unittest.TestCase):
    def ap(self, hits, n):
        return average_precision(np.array([hits], bool), n)[0]

    def test_lesson_example(self):
        self.assertAlmostEqual(self.ap([1, 0, 1, 0], 3), 56 / 101, places=6)

    def test_perfect(self):
        self.assertAlmostEqual(self.ap([1, 1, 1], 3), 1.0, places=6)

    def test_missing_boxes_lower_the_score(self):
        # Recall stops at 1/2, so 51 of the 101 grid points (0 to 0.50) have precision 1.
        self.assertAlmostEqual(self.ap([1], 2), 51 / 101, places=6)

    def test_recall_exactly_on_a_level_counts(self):
        # Recall stops at exactly 7/10, so the 71 levels from 0 to 0.70 have precision 1.
        self.assertAlmostEqual(self.ap([1] * 7, 10), 71 / 101, places=6)

    def test_later_precision_lifts_earlier_recall(self):
        # Raw precision is 0, 1/2, 2/3. The best at any recall up to 1 is 2/3.
        self.assertAlmostEqual(self.ap([0, 1, 1], 2), 2 / 3, places=6)

    def test_false_alarms_after_the_last_hit_cost_nothing(self):
        self.assertAlmostEqual(self.ap([1, 1, 0, 0, 0], 2), 1.0, places=6)

    def test_one_score_per_threshold(self):
        ap = average_precision(np.array([[1, 1], [0, 1], [0, 0]], bool), 2)
        np.testing.assert_allclose(ap, [1.0, 51 / 101 * 0.5, 0.0], atol=1e-6)


class SuppliedConversion(unittest.TestCase):
    def test_round_trip(self):
        boxes = np.array([[410, 166, 640, 405], [0, 0, 1920, 1080.0]])
        yolo = to_yolo(boxes, 1920, 1080)
        np.testing.assert_allclose(yolo[1], [0.5, 0.5, 1, 1])
        np.testing.assert_allclose(from_yolo(yolo, 1920, 1080), boxes, atol=1e-9)
