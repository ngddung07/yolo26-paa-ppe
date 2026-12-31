import unittest

import numpy as np

from dung_nms import box_iou, nms
from ppe.detector import classwise_nms, decode


def random_boxes(seed, n):
    rng = np.random.default_rng(seed)
    corner = rng.uniform(0, 60, (n, 2))
    return np.hstack([corner, corner + rng.uniform(10, 40, (n, 2))]), rng.permutation(n) / n, rng.integers(0, 3, n)


def kept_by_definition(boxes, scores, classes, thr):
    """A box is kept if no kept box of its class with a higher score overlaps it by more than thr."""
    keep = []
    for i in np.argsort(-scores):
        if all(classes[i] != classes[j] or box_iou(boxes[[i]], boxes[[j]])[0, 0] <= thr for j in keep):
            keep.append(int(i))
    return keep


class Decode(unittest.TestCase):
    # Two anchors, three classes. Columns are anchors.
    RAW = np.array([[100, 10], [50, 20], [40, 4], [20, 8],
                    [0.9, 0.1], [0.3, 0.2], [0.02, 0.25]], float)

    def found(self, conf):
        boxes, scores, classes = decode(self.RAW, conf)
        self.assertEqual((boxes.shape, scores.shape, classes.shape), ((len(scores), 4), (len(scores),), (len(scores),)))
        return sorted((*b.tolist(), round(float(s), 6), int(c)) for b, s, c in zip(boxes, scores, classes))

    def test_lesson_example(self):
        # The score 0.25 of anchor 1 equals conf, so it is dropped.
        self.assertEqual(self.found(0.25), [(80, 40, 120, 60, 0.3, 1), (80, 40, 120, 60, 0.9, 0)])

    def test_lower_conf_adds_the_second_anchor(self):
        self.assertIn((8, 16, 12, 24, 0.25, 2), self.found(0.15))
        self.assertEqual(len(self.found(0.15)), 4)

    def test_nothing_above_conf(self):
        boxes, scores, classes = decode(self.RAW, 0.95)
        self.assertEqual((boxes.shape, len(scores), len(classes)), ((0, 4), 0, 0))

    def test_more_anchors_than_classes(self):
        raw = np.zeros((4 + 2, 50))
        raw[2:4] = 2
        raw[5, 33] = 0.7
        boxes, scores, classes = decode(raw, 0.5)
        np.testing.assert_allclose(boxes, [[-1, -1, 1, 1]])
        self.assertEqual((scores.tolist(), classes.tolist()), ([0.7], [1]))


class ClasswiseNms(unittest.TestCase):
    def test_different_classes_do_not_suppress_each_other(self):
        boxes = np.array([[0, 0, 10, 10]] * 3, float)
        keep = classwise_nms(boxes, np.array([0.6, 0.9, 0.8]), np.array([4, 7, 4]), 0.5)
        self.assertEqual(list(keep), [1, 2])

    def test_random_boxes_against_the_definition(self):
        for seed in range(20):
            boxes, scores, classes = random_boxes(seed, 40)
            with self.subTest(seed=seed):
                self.assertEqual(list(classwise_nms(boxes, scores, classes, 0.4)),
                                 kept_by_definition(boxes, scores, classes, 0.4))

    def test_one_class_equals_plain_nms(self):
        boxes, scores, _ = random_boxes(99, 60)
        self.assertEqual(list(classwise_nms(boxes, scores, np.zeros(60, int), 0.5)), list(nms(boxes, scores, 0.5)))

    def test_result_can_index_an_array(self):
        boxes, scores, classes = random_boxes(5, 10)
        self.assertEqual(scores[classwise_nms(boxes, scores, classes, 0.5)].max(), scores.max())

    def test_no_boxes(self):
        keep = classwise_nms(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), 0.5)
        self.assertEqual(len(np.zeros(0)[keep]), 0)
