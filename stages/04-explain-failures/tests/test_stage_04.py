import unittest

import numpy as np

from ppe.failures import low_contrast, sort_errors

A, B = 6, 7     # two classes, for example mask absent and mask incomplete


class SortErrors(unittest.TestCase):
    def check(self, ious, det, gt, kinds, missed):
        got_kinds, got_missed = sort_errors(np.array(ious, float).reshape(len(det), len(gt)), np.array(det), np.array(gt))
        self.assertEqual(list(got_kinds), kinds)
        self.assertEqual([bool(m) for m in got_missed], missed)

    def test_lesson_example(self):
        self.check([[0.8, 0, 0, 0], [0.7, 0, 0, 0], [0, 0.6, 0, 0], [0, 0, 0.3, 0], [0, 0, 0, 0.05]],
                   [A, A, A, A, A], [A, B, A, A],
                   ["correct", "duplicate", "wrong class", "wrong location", "background"],
                   [False, False, False, True])

    def test_second_class_on_a_box_that_is_already_correct(self):
        self.check([[0.9], [0.9]], [A, B], [A], ["correct", "wrong class"], [False])

    def test_correct_match_is_found_even_after_a_wrong_class_detection(self):
        self.check([[0.9], [0.6]], [B, A], [A], ["wrong class", "correct"], [False])

    def test_duplicate_wins_over_wrong_class(self):
        # Detection 1 overlaps a B label more, but its own class's label is already taken: it is a duplicate.
        self.check([[0.8, 0.0], [0.7, 0.9]], [A, A], [A, B], ["correct", "duplicate"], [False, True])

    def test_wrong_class_wins_over_wrong_location(self):
        self.check([[0.3, 0.7]], [A], [A, B], ["wrong class"], [True, False])

    def test_poor_overlap_with_another_class_is_background(self):
        self.check([[0.4]], [A], [B], ["background"], [True])

    def test_boundaries(self):
        self.check([[0.5]], [A], [A], ["correct"], [False])
        self.check([[0.1]], [A], [A], ["wrong location"], [False])

    def test_no_detections(self):
        self.check([], [], [A, B], [], [True, True])

    def test_no_labelled_boxes(self):
        self.check([], [A, B], [], ["background", "background"], [])

    def test_two_people_side_by_side(self):
        self.check([[0.8, 0.6], [0.7, 0.55]], [A, A], [A, A], ["correct", "correct"], [False, False])


class LowContrast(unittest.TestCase):
    IMAGE = np.array([[[0, 0, 0], [200, 100, 60]]], np.uint8)      # the mean is 60

    def test_lesson_example(self):
        np.testing.assert_array_equal(low_contrast(self.IMAGE, 0.5), [[[30, 30, 30], [130, 80, 60]]])

    def test_factor_one_changes_nothing(self):
        np.testing.assert_array_equal(low_contrast(self.IMAGE, 1.0), self.IMAGE)

    def test_factor_zero_is_flat(self):
        self.assertTrue((low_contrast(self.IMAGE, 0.0) == 60).all())

    def test_output_is_an_image_and_the_input_is_untouched(self):
        image = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
        before = image.copy()
        out = low_contrast(image, 0.3)
        self.assertEqual((out.dtype, out.shape), (np.uint8, image.shape))
        np.testing.assert_array_equal(image, before)
        self.assertAlmostEqual(out.std() / image.std(), 0.3, delta=0.01)
