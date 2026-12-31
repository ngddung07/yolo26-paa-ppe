# PPE detection on unseen video

**Question:** how much of a protective-equipment detector's score comes from having seen the same video during training?

The [R2PPE](https://zenodo.org/doi/10.5281/zenodo.13851664) authors split their images at random, by frame. All 26 videos appear in both train and test, and 96.3% of test frames have a training frame about one second away ([label audit](reports/label-audit.md)). This project trains the same small YOLO model with and without frames from the test videos, and measures the difference per video.

**Status:** no model has been trained and no image has been viewed. There are no results yet.

## Who wrote what

| Part | Author |
|---|---|
| `ppe/`: scoring, experiment design, detection, error analysis, PAA assignment | Dung (starter stubs until each stage is done) |
| `dung_nms.py`: IoU and NMS, copied unchanged from an earlier exercise | Dung |
| `plumbing/`, `runs/`, `scripts/`, `cli.py`, `grade.py`, lessons and tests | Claude |

## Build it

You need Python 3.10+ and NumPy. The four stages run offline, with no images or GPU.

1. [Turn labels into a scored baseline](stages/01-label-to-score/docs/en.md)
2. [Measure the seen-video gap](stages/02-seen-vs-unseen/docs/en.md)
3. [Run your own NMS inside YOLO](stages/03-own-nms/docs/en.md)
4. [Explain the failures](stages/04-explain-failures/docs/en.md)
5. [Replace YOLO26's assignment with PAA](stages/05-paa-assignment/docs/en.md): needs PyTorch and scikit-learn, so grade it with `.venv/bin/python grade.py --stage 5`. Designed from Dung's spec, `docs/paa-spec.txt`.

Read a lesson, write the code in `ppe/`, then grade it. A new workspace fails on purpose.

```bash
python3 grade.py --stage 1
```

`grade.py --stage N` checks stages 1 to N. For exact inputs and outputs, see [API.md](API.md).

To work with a tutor, open Claude Code in this folder and say "start stage 1".

## Use it on real data

`data/annotations` must hold the unzipped R2PPE annotations, or set `PPE_ANNOTATIONS` to their folder.

| Command | Needs stage | What it does |
|---|---|---|
| `python3 cli.py leak` | 1 | Scores label copying on the authors' split |
| `python3 cli.py dry-run` | 2 | Runs the whole comparison with copied labels |
| `python3 cli.py splits` | 2 | Freezes the five folds, once |
| `python3 cli.py score DETS.npz --fold 1` | 2 | Scores saved detections per video |
| `python3 cli.py compare A.json B.json` | 2 | Compares two score tables by video |
| `python3 cli.py errors DETS.npz --fold 1` | 4 | Counts each kind of error |

## Real runs

Set up the environment once (about 6 GB, with CUDA 13.2 builds of PyTorch):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
```

Run the commands below with `.venv/bin/python`. Each step marked **ask** needs Dung's approval.

| Step | Command | Checked so far |
|---|---|---|
| **Ask:** download 34.5 GB | `python3 runs/fetch_images.py --to data --yes` | Parallel chunks, resume after cut connections and MD5 check, on a local test server. Approved and started 29 Dec 2026 |
| Convert to JPEG | `python3 runs/convert_images.py FOLDER/images.zip` | On a made-up zip of 12 images |
| Look at 50 images | `python3 runs/draw_boxes.py` | Drawing one made-up image |
| Overfit 20 images | `python3 runs/train.py overfit` | **Never run** |
| Time one epoch | `python3 runs/train.py time --imgsz 640` | **Never run** |
| **Ask:** baseline and main runs | `python3 runs/train.py run --fold 1 --version a` | Only that it refuses to start without approval |
| Predict | `python3 runs/predict.py WEIGHTS --fold 1 --imgsz 640 --out FILE.npz` | Its reading of raw output matched Ultralytics' own 5 detections on the sample `bus.jpg` with pretrained weights. Never run on this dataset |

| Stage 5 smoke test | `python3 runs/train.py head-smoke --assign paa --init random` | All four cells, with Dung's `ppe/paa.py`: 2 epochs on 16 made-up images. Startup checks passed, and the 390 frozen tensors were unchanged afterwards |
| Stage 5, one epoch | `python3 runs/train.py head --assign tal --init coco --fold 1 --epochs 1` | Fold 1, version A, 7,919 frames, RTX 3050: PAA 47.5 s, TAL 41.0 s of training per epoch, plus about 16 s start-up |
| **Ask:** stage 5 pilot and the 20 runs | `python3 runs/train.py head --assign paa --init coco --fold F --epochs N` | Refuses over one epoch unless `head_runs_approved: true` |

The stage 1–4 modes of `runs/train.py` have not been run yet, so expect to fix something the first time.

### Stage 5 design

Fixed by Dung on 30 Dec 2026, from `docs/paa-spec.txt` and github.com/kkhoot/PAA: only layer 23 trains; the one-to-one branch is removed in all four cells; candidates are the 9 in-box cells nearest each label's centre on each level; the score is focal loss over all classes plus $-\log$ IoU with λ = 1; 2-component EM, 10 steps; positives by the reference's density cutoff, all candidates when fewer than 4. In the COCO-head cells, only each level's last class conv (80 → 18) starts random; the random-head cells reset the same 80-wide head. Each run writes `head_checks.json` and `assign_diag.jsonl`.

## Limits

- These are simulated hospital scenes with 13 participants, not a cleanroom.
- The same people may appear in several videos, so "unseen video" does not mean "unseen person".
- The paper's best score (YOLOv5l, 54.3 AP over all classes) uses a larger model and a different split. It cannot be compared directly with results here.
- PAPR appears in only 2 videos (folds 4 and 5), goggles in 4 and prescription glasses in 5, so their scores rest on very few videos. 10 videos label almost no gloves, so fold 5 cannot score gloves.

## Licence and data

Ultralytics YOLO is AGPL-3.0, so this project's code is AGPL-3.0 (`LICENSE`). No trained weights are published, by Dung's decision: see `reports/licence-check.md`, and `release/README.md` for the recipe to rebuild the stage 5 model. R2PPE is CC BY-NC 4.0: credit it, use it non-commercially, and link to it instead of copying images or labels here. People in the images are identifiable, so blur faces in any example you show.
