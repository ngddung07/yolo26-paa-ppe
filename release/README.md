# Recipe: train YOLO26n's head with probabilistic anchor assignment on R2PPE

No weights are published, by Dung's decision (31 Dec 2026, see `reports/licence-check.md`): R2PPE is CC BY-NC 4.0 and Ultralytics treats trained weights as AGPL-3.0, and the two may not combine. This recipe rebuilds the model instead. On one RTX 3050 laptop GPU, the release model takes about 30 minutes and the whole study about 8 hours.

What it builds: YOLO26n (Ultralytics 8.4.265) from COCO weights, with layers 0–22 frozen and only the Detect head trained, using PAA in place of task-aligned assignment and without the one-to-one branch (so the model needs NMS). Results are in `reports/stage5-writeup.md`.

## 1. Environment

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
```

About 6 GB, with CUDA 13.2 builds of PyTorch. `yolo26n.pt` (COCO weights) is downloaded by Ultralytics on first use.

## 2. Data

Get R2PPE from its authors, https://zenodo.org/doi/10.5281/zenodo.13851664 (CC BY-NC 4.0: credit it and use it non-commercially). Put the unzipped annotations in `data/annotations` (or set `PPE_ANNOTATIONS`), then convert the images:

```bash
.venv/bin/python runs/convert_images.py data/images.zip
```

This writes JPEGs and YOLO labels to `outputs/data/`. The five folds are already frozen in `splits/`.

## 3. Check the code

```bash
.venv/bin/python grade.py --stage 5 --only
.venv/bin/python runs/train.py head-smoke --assign paa --init coco
```

The first runs the 19 tests of `ppe/paa.py`; the second trains 2 epochs on 16 made-up images and runs the startup checks.

## 4. Train

Runs over one epoch are refused unless `head_runs_approved: true` in `configs/experiment.yaml`. Set it for your own runs.

The release model, on all 26 videos:

```bash
.venv/bin/python runs/train.py head --assign paa --init coco --all-videos --epochs 30
```

The study, 4 cells × 5 folds, version A, seed 0: one run per combination of `--assign {paa,tal}`, `--init {coco,random}` and `--fold {1..5}`, for example

```bash
.venv/bin/python runs/train.py head --assign paa --init coco --fold 1 --epochs 30
```

Each run writes `head_checks.json` (startup checks) and `assign_diag.jsonl` (positives per label, per-level shares, fallback rate) beside its weights in `outputs/train/`.

## 5. Score the study

For each run, predict on its fold's test videos and score each video:

```bash
.venv/bin/python runs/predict.py outputs/train/head_paa_coco_fold1_seed0_e30/weights/last.pt --fold 1 --imgsz 640 --out outputs/dets/head_paa_coco_fold1.npz
.venv/bin/python cli.py score outputs/dets/head_paa_coco_fold1.npz --fold 1 > outputs/scores/head_paa_coco_fold1.json
```

Join each cell's five fold tables into one 26-video table, compare cells with `cli.py compare A.json B.json`, and break results down by class and size with `PYTHONPATH=. .venv/bin/python runs/stage5_breakdown.py`.

I measured a per-video mean mAP50-95 of 0.0760 (PAA) and 0.0739 (task-aligned) for the COCO-start cells; other GPUs, CUDA versions or seeds can change the last digits.

## Licence

Code: AGPL-3.0 (`LICENSE`), as Ultralytics' code is. Data: not included; R2PPE's own licence applies. People in R2PPE are identifiable: blur faces in any example you show.
