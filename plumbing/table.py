"""Combine the learner's functions into per-video scores. Supplied code, written by Claude."""
import collections

import numpy as np

from dung_nms import box_iou
from plumbing.labels import FOCUS, NAMES, video

THRESHOLDS = np.linspace(0.5, 0.95, 10)
NOTHING = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "classes": np.zeros(0, int)}


def class_ap(labels, dets, frames, c):
    """AP of class c at each threshold over the given frames, plus the number of labelled boxes."""
    from ppe.scoring import average_precision, match
    hits, scores, total = [], [], 0
    for f in frames:
        gt = labels[f]["boxes"][labels[f]["classes"] == c]
        d = dets.get(f, NOTHING)
        keep = d["classes"] == c
        s = d["scores"][keep]
        order = np.argsort(-s, kind="stable")
        total += len(gt)
        if len(s):
            hits.append(match(box_iou(d["boxes"][keep][order], gt), THRESHOLDS))
            scores.append(s[order])
    if not total:
        return None, 0
    if not hits:
        return np.zeros(len(THRESHOLDS)), total
    order = np.argsort(-np.concatenate(scores), kind="stable")
    return average_precision(np.concatenate(hits, axis=1)[:, order], total), total


def video_scores(labels, dets, frames, classes=FOCUS, min_boxes=20):
    """{video: {"map": mAP50-95, "map50": ..., "classes": {name: AP50-95}}}. "map" is None if no class qualifies.

    A class counts for a video only if it has at least min_boxes labelled boxes in that video's frames.
    """
    by_video = collections.defaultdict(list)
    for f in frames:
        by_video[video(f)].append(f)
    out = {}
    for v, fs in sorted(by_video.items()):
        aps = {}
        for c in classes:
            if sum((labels[f]["classes"] == c).sum() for f in fs) >= min_boxes:
                aps[NAMES[c]] = class_ap(labels, dets, fs, c)[0]
        out[v] = {"map": float(np.mean([a.mean() for a in aps.values()])) if aps else None,
                  "map50": float(np.mean([a[0] for a in aps.values()])) if aps else None,
                  "classes": {n: float(a.mean()) for n, a in aps.items()}}
    return out


def compare(a, b, seed=0):
    """Pair two score tables by video. The sample size is the number of videos."""
    from plumbing.stats import wilcoxon
    from ppe.experiment import bootstrap_interval
    if set(a) != set(b):
        raise ValueError("A and B must be scored on the same videos")
    used = [v for v in sorted(a) if a[v]["map"] is not None and b[v]["map"] is not None]
    diff = np.array([a[v]["map"] - b[v]["map"] for v in used])
    mean, low, high = bootstrap_interval(diff, 10_000, seed)
    return {"videos": len(used), "left_out": sorted(set(a) - set(used)),
            "mean_a": float(np.mean([a[v]["map"] for v in used])),
            "mean_b": float(np.mean([b[v]["map"] for v in used])),
            "a_minus_b": float(mean), "low": float(low), "high": float(high), "wilcoxon_p": wilcoxon(diff)}
