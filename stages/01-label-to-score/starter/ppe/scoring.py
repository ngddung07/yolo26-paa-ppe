"""Stage 1: turn matched boxes into an average precision score."""
import numpy as np


def match(ious, thresholds):
    raise NotImplementedError("match")


def average_precision(hits, n_gt):
    raise NotImplementedError("average_precision")
