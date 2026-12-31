"""Stage 4: name each error, and make harder copies of the test images."""
import numpy as np


def sort_errors(ious, det_classes, gt_classes):
    raise NotImplementedError("sort_errors")


def low_contrast(image, factor):
    raise NotImplementedError("low_contrast")
