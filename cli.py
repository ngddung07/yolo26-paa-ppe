"""Run your finished stages on real labels or real detections. Supplied code, written by Claude.

python3 cli.py leak                       stage 1: score label copying on the authors' split
python3 cli.py dry-run                    stage 2: the whole A versus B comparison, with copied labels
python3 cli.py splits                     stage 2: freeze the five folds to splits/
python3 cli.py score DETS.npz --fold 1    stage 2: score saved detections per video
python3 cli.py compare A.json B.json      stage 2: compare saved score tables
python3 cli.py errors DETS.npz --fold 1   stage 4: sort the errors at one confidence threshold

"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

from dung_nms import box_iou                                                    # noqa: E402
from plumbing.checks import check_split                                         # noqa: E402
from plumbing.copier import copy_labels                                         # noqa: E402
from plumbing.labels import FOLDS, NAMES, load_detections, load_labels          # noqa: E402
from plumbing.table import compare, video_scores                                # noqa: E402

NOT_A_MODEL = "These scores come from copied labels. No model or image was used."
SPLITS = ROOT / "splits"


def split_for(labels, fold, seed=0):
    from ppe.experiment import make_split
    split = make_split(list(labels), FOLDS[fold], seed)
    check_split(split, FOLDS[fold])
    return split


def frozen(fold):
    path = SPLITS / f"fold{fold}.json"
    if not path.exists():
        sys.exit(f"{path} does not exist yet; run: python3 cli.py splits")
    split = json.loads(path.read_text())
    check_split(split, FOLDS[fold])
    return split


def summary(table):
    return {k: round(float(np.mean([r[k] for r in table.values() if r[k] is not None])), 4) for k in ("map", "map50")}


def leak(args):
    labels = load_labels()
    train, test = list(load_labels("train")), list(load_labels("test"))
    print(NOT_A_MODEL)
    for title, same in (("nearest training frame, same video", True), ("random training frame, other video", False)):
        table = video_scores(labels, copy_labels(labels, train, test, same_video=same), test)
        print(f"  copied from {title}: {summary(table)}")


def dry_run(args):
    labels, a, b = load_labels(), {}, {}
    for fold in FOLDS:
        s = split_for(labels, fold)
        print(f"fold {fold}: train {len(s['a_train'])} for A and {len(s['b_train'])} for B, test {len(s['test'])}")
        a |= video_scores(labels, copy_labels(labels, s["a_train"], s["test"]), s["test"])
        b |= video_scores(labels, copy_labels(labels, s["b_train"], s["test"]), s["test"])
    print(NOT_A_MODEL)
    print(json.dumps(compare(a, b), indent=1))


def splits(args):
    if SPLITS.exists():
        sys.exit("splits/ already exists. Frozen splits must not change, so nothing was written.")
    labels = load_labels()
    done = {f: split_for(labels, f, args.seed) for f in FOLDS}      # check all five before writing any
    SPLITS.mkdir()
    for f, s in done.items():
        (SPLITS / f"fold{f}.json").write_text(json.dumps(s, indent=0))
        print(f"fold {f}:", {k: len(v) for k, v in s.items()})


def frames_for(args, dets):
    frames = json.loads(Path(args.frames).read_text()) if args.frames else frozen(args.fold)["test"]
    if set(dets) != set(frames):
        sys.exit(f"{args.dets} does not cover exactly the {len(frames)} chosen frames")
    return frames


def score(args):
    labels, dets = load_labels(), load_detections(args.dets)
    test = frames_for(args, dets)
    table = video_scores(labels, dets, test)
    print(json.dumps(table, indent=1))
    print("mean over videos:", summary(table), file=sys.stderr)


def compare_files(args):
    print(json.dumps(compare(*(json.loads(Path(p).read_text()) for p in (args.a, args.b))), indent=1))


def errors(args):
    from ppe.failures import sort_errors
    labels, dets = load_labels(), load_detections(args.dets)
    kinds = collections.defaultdict(collections.Counter)
    side = lambda b: np.sqrt(np.prod(b[2:] - b[:2]))
    size = lambda b: "small" if side(b) < 32 else "medium" if side(b) < 96 else "large"
    for f in frames_for(args, dets):
        gt, d = labels[f], dets[f]
        order = np.argsort(-d["scores"], kind="stable")
        order = order[d["scores"][order] >= args.conf]
        boxes, classes = d["boxes"][order], d["classes"][order]
        names, missed = sort_errors(box_iou(boxes, gt["boxes"]), classes, gt["classes"])
        rows = [*zip(names, boxes, classes), *(("missed", b, c) for b, c, m in
                                               zip(gt["boxes"], gt["classes"], missed) if m)]
        for kind, box, c in rows:
            for group in ("all", f"class {NAMES[c]}", f"size {size(box)}", "dense" if gt["dense"] else "not dense"):
                kinds[group][kind] += 1
    print(json.dumps(kinds, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("leak").set_defaults(run=leak)
    sub.add_parser("dry-run").set_defaults(run=dry_run)
    s = sub.add_parser("splits")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(run=splits)
    for name, run in (("score", score), ("errors", errors)):
        s = sub.add_parser(name)
        s.add_argument("dets")
        where = s.add_mutually_exclusive_group(required=True)
        where.add_argument("--fold", type=int, choices=FOLDS)
        where.add_argument("--frames", help="JSON list of frame names, for example the baseline's")
        s.set_defaults(run=run)
        if name == "errors":
            s.add_argument("--conf", type=float, default=0.25)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(run=compare_files)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
