"""Stage 2: build a fair seen-video versus unseen-video comparison."""
import numpy as np

from plumbing.labels import video


def make_split(frames, fold_videos, seed):
    raise NotImplementedError("make_split")


def bootstrap_interval(differences, resamples, seed):
    raise NotImplementedError("bootstrap_interval")
