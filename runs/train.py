"""Train YOLO26n. Written by Claude. Run with .venv/bin/python. The stage 1-4 modes have not been run yet.

python3 runs/train.py overfit                             20 images; the model should learn them almost perfectly
python3 runs/train.py time --imgsz 640 --batch 16         one epoch, to estimate the main experiment
python3 runs/train.py baseline                            fold 1, with whole videos held out
python3 runs/train.py run --fold 1 --version a --seed 0   one of the 10 main runs

Stage 5, the assignment study (head only):
python3 runs/train.py head-smoke --assign paa --init random  2 epochs on 16 made-up images, to test the plumbing
python3 runs/train.py head --assign paa --init coco --fold 1 --epochs 1   version A; 4 cells x 5 folds = 20 runs
python3 runs/train.py head --assign paa --init coco --all-videos --epochs 30   all 26 videos, for release only
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cli import frozen                                                       # noqa: E402
from plumbing.labels import FOLDS, load_labels, video                        # noqa: E402

OUT = ROOT / "outputs"


def settings():
    from ultralytics.utils import YAML                  # Ultralytics has its own reader; PyYAML is not installed
    cfg = YAML.load(ROOT / "configs" / "experiment.yaml")
    empty = [k for k, v in cfg.items() if v is None]
    if empty:
        sys.exit(f"fill these in configs/experiment.yaml first: {empty}")
    if cfg["long_runs_approved"] is not True:
        sys.exit("Dung has not approved long runs yet (long_runs_approved in configs/experiment.yaml)")
    return cfg


def train(name, frames, imgsz, batch, epochs, seed=0, model="yolo26n.pt", **extra):
    return fit(name, frames, imgsz, batch, epochs, seed, model, **extra)


def head_trainer(a):
    from plumbing.heads import HEAD, make_trainer
    return {"trainer": make_trainer(a.assign, a.init), "freeze": HEAD}


def smoke(a):
    """16 made-up images with coloured boxes: proves the head plumbing runs end to end, nothing more."""
    import numpy as np
    from PIL import Image
    folder = OUT / "smoke" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / "labels").mkdir(exist_ok=True)
    g = np.random.default_rng(0)
    for i in range(16):
        img = np.full((160, 160, 3), 90, np.uint8)
        rows = []
        for _ in range(g.integers(2, 6)):
            c = int(g.integers(0, 4))
            w, h = g.integers(12, 60, 2)
            x, y = g.integers(0, 160 - w), g.integers(0, 160 - h)
            img[y:y + h, x:x + w] = [(230, 40, 40), (40, 230, 40), (40, 40, 230), (230, 230, 40)][c]
            rows.append(f"{c} {(x + w / 2) / 160:.5f} {(y + h / 2) / 160:.5f} {w / 160:.5f} {h / 160:.5f}")
        Image.fromarray(img).save(folder / f"s{i:02d}.jpg")
        (folder.parent / "labels" / f"s{i:02d}.txt").write_text("\n".join(rows) + "\n")
    return fit(f"smoke_{a.assign}_{a.init}", None, 160, 4, 2, a.seed, image_list=sorted(folder.glob("*.jpg")),
               workers=0, mosaic=0, exist_ok=True, **head_trainer(a))


def fit(name, frames, imgsz, batch, epochs, seed=0, model="yolo26n.pt", image_list=None, **extra):
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    lists = OUT / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    path = lambda f: str(OUT / "data" / "images" / f"{Path(f).stem}.jpg")
    images = [str(f) for f in image_list] if image_list is not None else list(map(path, frames))
    (lists / f"{name}.txt").write_text("\n".join(images) + "\n")
    # Ultralytics insists on a validation list. It gets training frames, so it can never leak test frames,
    # and nothing is chosen with it: only last.pt is used.
    (lists / f"{name}_val.txt").write_text("\n".join(images[:50]) + "\n")
    from plumbing.labels import NAMES
    data = lists / f"{name}.yaml"
    YAML.save(data, {"path": str(lists), "train": f"{name}.txt", "val": f"{name}_val.txt",
                     "names": dict(enumerate(NAMES))})
    start = time.time()
    YOLO(model).train(data=str(data), imgsz=imgsz, batch=batch, epochs=epochs, seed=seed, deterministic=True,
                      **{"patience": 0, "val": False, "plots": False, "project": str(OUT / "train"), "name": name,
                         "exist_ok": False, **extra})
    seconds = time.time() - start
    print(f"{name}: {seconds / 60:.1f} min, weights: {OUT / 'train' / name / 'weights' / 'last.pt'}")
    return seconds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["overfit", "time", "baseline", "run", "head-smoke", "head"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fold", type=int, choices=FOLDS, default=1)
    p.add_argument("--all-videos", action="store_true", help="head mode: train on all 26 videos, for a release model")
    p.add_argument("--version", choices=["a", "b"], default="a")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assign", choices=["tal", "paa"], default="tal")
    p.add_argument("--init", choices=["coco", "random"], default="coco")
    p.add_argument("--epochs", type=int, default=1)
    a = p.parse_args()
    if a.mode == "head-smoke":
        return smoke(a)
    outside = sorted(f for f in load_labels() if video(f) not in FOLDS[1])
    if a.mode == "overfit":
        # No augmentation: the point is to memorise these exact images.
        train("overfit", outside[::len(outside) // 20][:20], a.imgsz, 4, 200, mosaic=0, fliplr=0, scale=0, translate=0)
    elif a.mode == "time":
        seconds = train(f"time_{a.imgsz}", outside, a.imgsz, a.batch, 1)
        print(f"10 runs take about {10 * seconds / 3600:.1f} hours per epoch of training, including start-up time")
    elif a.mode == "baseline":
        cfg = settings()
        held = set(cfg["validation_videos"])
        if not held or not held <= {video(f) for f in outside}:
            sys.exit("validation_videos must name whole videos outside fold 1")
        (OUT / "lists").mkdir(parents=True, exist_ok=True)
        (OUT / "lists" / "baseline_eval.json").write_text(json.dumps([f for f in outside if video(f) in held]))
        train("baseline", [f for f in outside if video(f) not in held], cfg["imgsz"], cfg["batch"], cfg["epochs"],
              model=cfg["model"])
    elif a.mode == "head":
        from ultralytics.utils import YAML
        cfg = YAML.load(ROOT / "configs" / "experiment.yaml")
        if a.epochs > 1 and cfg.get("head_runs_approved") is not True:
            sys.exit("runs over one epoch need Dung's approval (head_runs_approved in configs/experiment.yaml)")
        if a.all_videos:                                           # a release model: nothing held out, never scored
            frames, where = sorted(load_labels()), "all"
        else:
            frames, where = frozen(a.fold)["a_train"], f"fold{a.fold}"   # version A, every fold (Dung, 31 Dec 2026)
        train(f"head_{a.assign}_{a.init}_{where}_seed{a.seed}_e{a.epochs}", frames, a.imgsz, a.batch, a.epochs, a.seed,
              **head_trainer(a))
    else:
        cfg = settings()
        frames = frozen(a.fold)[f"{a.version}_train"]            # frozen() repeats the leakage checks
        train(f"fold{a.fold}_{a.version}_seed{a.seed}", frames, cfg["imgsz"], cfg["batch"], cfg["epochs"], a.seed,
              cfg["model"])


if __name__ == "__main__":
    main()
