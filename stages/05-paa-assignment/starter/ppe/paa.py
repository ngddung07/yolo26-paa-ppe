"""Stage 5: probabilistic anchor assignment (PAA) for YOLO26's one-to-many branch.

Everything here is PyTorch and batched: one row per labelled box. See stages/05-paa-assignment/docs/en.md.
"""
import math

import torch
import torch.nn.functional as F


def candidates(centres, levels, gt_boxes, in_box, k=9):
    """centres (A, 2) cell centres in pixels; levels (A,) 0, 1 or 2; gt_boxes (N, 4) x1 y1 x2 y2;
    in_box (N, A) bool. Return (N, A) bool: per level, the k in-box cells nearest each box's centre."""
    raise NotImplementedError("candidates")


def score(logits, gt_classes, ious, alpha=0.25, gamma=2.0):
    """logits (N, K, C); gt_classes (N,); ious (N, K) in (0, 1].
    Return two (N, K) tensors: the focal class cost summed over all C classes, and the box cost -log IoU."""
    raise NotImplementedError("score")


def fit_gmm(x, valid, steps=10, reg=1e-6):
    """x (N, K) costs; valid (N, K) bool. Return means, variances, weights, each (N, 2)."""
    raise NotImplementedError("fit_gmm")


def positives(x, valid, steps=10, min_candidates=4, reg=1e-6):
    """x (N, K) costs; valid (N, K) bool. Return (N, K) bool, the positive cells."""
    raise NotImplementedError("positives")
