"""Stage 5 breakdown from saved scores and detections: per class and per box size. No new runs.

Written by Claude, 31 Dec 2026. Run from the project root: PYTHONPATH=. .venv/bin/python runs/stage5_breakdown.py
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from cli import frozen                                            # noqa: E402
from plumbing.labels import FOCUS, NAMES, load_detections, load_labels, video   # noqa: E402
from plumbing.stats import wilcoxon                               # noqa: E402
from plumbing.table import class_ap                               # noqa: E402
from ppe.experiment import bootstrap_interval                     # noqa: E402

S = Path("outputs/scores")
CELLS = ["paa_coco", "tal_coco", "paa_random", "tal_random"]
PAIRS = [("paa_coco", "tal_coco"), ("paa_random", "tal_random")]
# COCO's small / medium / large in 640-px training-image pixels; labels are in 1920 x 1080 pixels (x3 per side).
EDGES = (32 ** 2 * 9, 96 ** 2 * 9)
SIZES = ("small", "medium", "large")
MIN_BOXES = 20


def paired(a, b):
    """a, b: {video: value}. Mean difference, bootstrap interval, Wilcoxon p over videos present in both."""
    used = sorted(v for v in a if v in b and a[v] is not None and b[v] is not None)
    d = np.array([a[v] - b[v] for v in used])
    if len(d) < 2:
        return {"videos": len(d)}
    mean, low, high = bootstrap_interval(d, 10_000, 0)
    return {"videos": len(d), "mean_a": float(np.mean([a[v] for v in used])), "mean_b": float(np.mean([b[v] for v in used])),
            "a_minus_b": float(mean), "low": float(low), "high": float(high), "wins": int((d > 0).sum()),
            "wilcoxon_p": wilcoxon(d)}


def row(name, r):
    if "mean_a" not in r:
        return f"{name:28s} n={r['videos']}"
    return (f"{name:28s} n={r['videos']:2d}  {r['mean_a']:.4f} {r['mean_b']:.4f}  {r['a_minus_b']:+.4f} "
            f"[{r['low']:+.4f}, {r['high']:+.4f}]  wins {r['wins']:2d}/{r['videos']:2d}  p={r['wilcoxon_p']:.3f}")


def size_of(boxes):
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    return np.searchsorted(EDGES, area, side="right")


def main():
    out = {"per_class": {}, "per_size": {}, "pooled_per_class": {}, "pooled_per_size": {}}
    tables = {c: json.loads((S / f"cell_{c}.json").read_text()) for c in CELLS}

    print("== Per class, AP50-95 per video (videos with >= 20 boxes of the class), PAA minus TAL")
    for a, b in PAIRS:
        print(f"-- {a} vs {b}")
        for c in FOCUS:
            n = NAMES[c]
            r = paired({v: t["classes"].get(n) for v, t in tables[a].items()},
                       {v: t["classes"].get(n) for v, t in tables[b].items()})
            out["per_class"][f"{a}|{b}|{n}"] = r
            print(row(n, r))

    labels = load_labels()
    test = {f: frozen(f)["test"] for f in range(1, 6)}
    frames = [x for f in range(1, 6) for x in test[f]]
    dets = {}
    for c in CELLS:
        a, i = c.split("_")
        d = {}
        for f in range(1, 6):
            d |= load_detections(S.parent / "dets" / f"head_{a}_{i}_fold{f}.npz")
        dets[c] = d
    gt_size = {f: size_of(labels[f]["boxes"]) for f in frames}
    det_size = {c: {f: size_of(d[f]["boxes"]) for f in frames} for c, d in dets.items()}
    counts = collections.Counter()
    for f in frames:
        for c, s in zip(labels[f]["classes"], gt_size[f]):
            if c in FOCUS:
                counts[SIZES[s]] += 1
    print("\nfocus-class boxes by size over the 26 test videos:", dict(counts))

    def restrict(c, s):
        """Labels and detections of one size bucket only: an approximation to COCO's area ranges."""
        lab = {f: {"boxes": labels[f]["boxes"][gt_size[f] == s], "classes": labels[f]["classes"][gt_size[f] == s]}
               for f in frames}
        k = {f: det_size[c][f] == s for f in frames}
        det = {f: {key: dets[c][f][key][k[f]] for key in ("boxes", "scores", "classes")} for f in frames}
        return lab, det

    by_video = collections.defaultdict(list)
    for f in frames:
        by_video[video(f)].append(f)
    print("\n== Per box size, mAP50-95 per video over focus classes with >= 20 boxes of that size in the video")
    size_tables = {}
    for c in CELLS:
        for s in range(3):
            lab, det = restrict(c, s)
            per_video = {}
            for v, fs in by_video.items():
                aps = [class_ap(lab, det, fs, k)[0] for k in FOCUS
                       if sum((lab[f]["classes"] == k).sum() for f in fs) >= MIN_BOXES]
                per_video[v] = (float(np.mean([x.mean() for x in aps])), float(np.mean([x[0] for x in aps]))) if aps else None
            size_tables[(c, s)] = per_video
            pooled = [class_ap(lab, det, frames, k) for k in FOCUS]
            pooled = [ap for ap, n in pooled if n >= MIN_BOXES]
            out["pooled_per_size"][f"{c}|{SIZES[s]}"] = {"map": float(np.mean([x.mean() for x in pooled])),
                                                        "map50": float(np.mean([x[0] for x in pooled]))}
    for a, b in PAIRS:
        print(f"-- {a} vs {b}")
        for s in range(3):
            for m, name in ((0, "mAP50-95"), (1, "mAP50")):
                get = lambda c: {v: (x[m] if x else None) for v, x in size_tables[(c, s)].items()}
                r = paired(get(a), get(b))
                out["per_size"][f"{a}|{b}|{SIZES[s]}|{name}"] = r
                print(row(f"{SIZES[s]} {name}", r))
    print("\n== Pooled over all 26 test videos (all frames together), mean over focus classes")
    for s in range(3):
        print(SIZES[s], {c: {k: round(x, 4) for k, x in out["pooled_per_size"][f"{c}|{SIZES[s]}"].items()} for c in CELLS})

    print("\n== Pooled per class over all 26 test videos, AP50-95 / AP50, all 18 classes")
    for k in range(18):
        vals = {c: class_ap(labels, dets[c], frames, k) for c in CELLS}
        n = vals[CELLS[0]][1]
        if not n:
            continue
        out["pooled_per_class"][NAMES[k]] = {"boxes": int(n), **{c: [float(v[0].mean()), float(v[0][0])] for c, v in vals.items()}}
        r = out["pooled_per_class"][NAMES[k]]
        print(f"{NAMES[k]:26s} boxes={n:6d}  coco: PAA {r['paa_coco'][0]:.4f} TAL {r['tal_coco'][0]:.4f} "
              f"({r['paa_coco'][0] - r['tal_coco'][0]:+.4f})  random: PAA {r['paa_random'][0]:.4f} TAL {r['tal_random'][0]:.4f} "
              f"({r['paa_random'][0] - r['tal_random'][0]:+.4f})  | AP50 coco {r['paa_coco'][1] - r['tal_coco'][1]:+.4f}")
    Path("reports/stage5-breakdown.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
