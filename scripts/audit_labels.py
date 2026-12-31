"""Audit the R2PPE labels: video mapping, split leakage, class coverage, box quality, folds.

Usage: python -I audit_labels.py <annotations_dir> <output_json>
Uses the standard library and NumPy. Reads labels only, never images.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

FOCUS = ["Gown_Absent_ga", "Gown_Incomplete_gi", "Gown_Complete_gc", "Glove_Absent_ha",
         "Glove_Complete_hc", "Regular_Mask_Complete_rc", "Mask_Absent_ma",
         "Mask_Incomplete_mi", "N95_complete_nc"]

PAIRS = [("move_sim_gg", "move_sim_gg2"), ("move_sim_papr", "move_sim_papr_gi")]


def parse(name):
    m = re.fullmatch(r"(.+)_(\d+)\.png", name)
    if not m:
        raise ValueError(f"cannot map {name!r} to a video")
    return m[1], int(m[2])


def iou(a, b):
    """IoU matrix for two arrays of [x, y, w, h] boxes."""
    a2, b2 = a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:]
    wh = np.clip(np.minimum(a2[:, None], b2[None]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh.prod(2)
    union = a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def matches(gt, pred, thr=0.5):
    """Greedy one-to-one matches of same-class boxes at IoU >= thr."""
    if not len(gt) or not len(pred):
        return 0
    m = iou(gt[:, 1:], pred[:, 1:]) * (gt[:, :1] == pred[:, 0][None])
    n = 0
    while m.max() >= thr:
        i, j = np.unravel_index(m.argmax(), m.shape)
        m[i, :] = m[:, j] = 0
        n += 1
    return n


def f1(pairs):
    tp = sum(matches(g, p) for g, p in pairs)
    return 2 * tp / sum(len(g) + len(p) for g, p in pairs)


def main(src, out):
    src = Path(src)
    data = {n: json.loads((src / f"{n}.json").read_text(encoding="utf-8")) for n in ("combined", "train", "test")}
    full = data["combined"]
    names = {c["id"]: c["name"] for c in full["categories"]}
    info = {i["id"]: parse(i["file_name"]) for i in full["images"]}
    files = {n: [i["file_name"] for i in d["images"]] for n, d in data.items()}
    r = {"images": len(info), "boxes": len(full["annotations"]), "videos": len({v for v, _ in info.values()})}

    # Split integrity
    tr, te, al = (set(files[n]) for n in ("train", "test", "combined"))
    r["split"] = {"train": len(tr), "test": len(te), "overlap": len(tr & te), "union_is_combined": tr | te == al,
                  "duplicate_names": len(files["combined"]) - len(al),
                  "videos_in_both": len({parse(f)[0] for f in tr} & {parse(f)[0] for f in te})}

    # Frame numbering
    by_video = collections.defaultdict(list)
    for v, k in info.values():
        by_video[v].append(k)
    r["numbering"] = {v: {"n": len(k), "min": min(k), "max": max(k),
                          "steps": collections.Counter(np.diff(sorted(k)).tolist()).most_common(3)}
                      for v, k in sorted(by_video.items())}

    # Box quality
    size = {i["id"]: (i["width"], i["height"]) for i in full["images"]}
    boxes = collections.defaultdict(list)
    q = collections.Counter()
    for a in full["annotations"]:
        x, y, w, h = a["bbox"]
        W, H = size[a["image_id"]]
        q["zero_or_negative"] += w <= 0 or h <= 0
        q["outside_image"] += x < 0 or y < 0 or x + w > W or y + h > H
        q["under_32px_square"] += w * h < 32 * 32
        if w > 0 and h > 0:  # zero-size boxes are counted above, then dropped
            boxes[a["image_id"]].append((a["category_id"], x, y, w, h))
    q["exact_duplicates"] = sum(len(b) - len(set(b)) for b in boxes.values())
    q["images_without_boxes"] = len(info) - len(boxes)
    r["box_quality"] = dict(q)

    # Class coverage by video
    cls = {n: collections.Counter() for n in names.values()}
    for i, bs in boxes.items():
        for b in bs:
            cls[names[b[0]]][info[i][0]] += 1
    r["classes"] = {n: {"boxes": sum(c.values()), "videos": len(c), "videos_with_20plus": sum(x >= 20 for x in c.values()),
                        "largest_video_share": round(max(c.values()) / sum(c.values()), 3)} for n, c in cls.items()}

    # Self-check: labels matched against themselves must score exactly 1
    sample = [np.array(b, float) for b in list(boxes.values())[:200]]
    assert f1([(b, b) for b in sample]) == 1.0

    # Leakage: distance to the nearest training frame, and a no-model "copy the labels" baseline
    arr = {info[i]: np.array(b, float) for i, b in boxes.items()}
    empty = np.zeros((0, 5))
    train_k = collections.defaultdict(list)
    for f in sorted(tr):  # a set has no fixed order between runs
        v, k = parse(f)
        train_k[v].append(k)
    rng = random.Random(0)
    near, same, other, gaps = [], [], [], []
    vids = sorted(train_k)
    for f in sorted(te):
        v, k = parse(f)
        n = min(train_k[v], key=lambda t: (abs(t - k), t))
        gaps.append(abs(n - k))
        gt = arr.get((v, k), empty)
        near.append((gt, arr.get((v, n), empty)))
        same.append((gt, arr.get((v, rng.choice(train_k[v])), empty)))
        w = rng.choice([x for x in vids if x != v])
        other.append((gt, arr.get((w, rng.choice(train_k[w])), empty)))
    g = np.array(gaps)
    r["leakage"] = {"gap_share": {f"<={d}": round(float((g <= d).mean()), 4) for d in (1, 2, 5)}, "max_gap": int(g.max()),
                    "copy_nearest_train_frame_f1": round(f1(near), 3),
                    "copy_random_frame_same_video_f1": round(f1(same), 3),
                    "copy_random_frame_other_video_f1": round(f1(other), 3)}

    # Search for 5 folds of whole videos: cover focus classes first, then balance image counts
    count = {v: len(k) for v, k in by_video.items()}
    # Names suggest these pairs share a session, so keep each pair in one fold
    unit = {v: [v] for v in count}
    for a, b in PAIRS:
        unit[a] += unit.pop(b)
    count = {u: sum(count[v] for v in vs) for u, vs in unit.items()}
    order, best = sorted(count), None
    for _ in range(20000):
        rng.shuffle(order)
        folds, load = [[] for _ in range(5)], [0] * 5
        for v in sorted(order, key=lambda v: -count[v] * rng.uniform(0.6, 1.4)):
            j = load.index(min(load))
            folds[j] += unit[v]
            load[j] += count[v]
        cover = sum(sum(cls[c][v] for v in f) >= 20 for c in FOCUS for f in folds)
        key = (cover, -max(load) + min(load))
        if best is None or key > best[0]:
            best = (key, [sorted(f) for f in folds], load)
    r["folds"] = {"focus_class_fold_cells_covered": f"{best[0][0]}/{5 * len(FOCUS)}", "images": best[2], "videos": best[1],
                  "missing": [[c, i] for c in FOCUS for i, f in enumerate(best[1]) if sum(cls[c][v] for v in f) < 20]}

    Path(out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


if __name__ == "__main__":
    for k, v in main(*sys.argv[1:]).items():
        print(f"== {k}")
        print("\n".join(f"{a}: {b}" for a, b in v.items()) if isinstance(v, dict) else v)
