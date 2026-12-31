"""A stand-in for a detector that copies labels from a training frame. Supplied code, written by Claude.

It never looks at an image. It only tests the experiment's machinery before any model exists.
"""
import collections
import random

import numpy as np

from plumbing.labels import parse


def copy_labels(labels, train, test, seed=0, same_video=True):
    """Copy from the nearest training frame of the same video, or from a random training frame if there is none."""
    rng, train = random.Random(seed), sorted(train)
    steps = collections.defaultdict(list)
    for f in train:
        steps[parse(f)[0]].append((parse(f)[1], f))
    out = {}
    for f in sorted(test):
        v, k = parse(f)
        if same_video and v in steps:
            gap, source = min((abs(j - k), g) for j, g in steps[v])
        else:
            gap, source = 100, rng.choice(train)
            while parse(source)[0] == v:
                source = rng.choice(train)
        boxes = labels[source]["boxes"]
        out[f] = {"boxes": boxes, "scores": np.full(len(boxes), 1 / (1 + gap)), "classes": labels[source]["classes"]}
    return out
