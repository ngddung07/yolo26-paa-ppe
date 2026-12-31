# Probabilistic anchor assignment for YOLO26n's head on R2PPE

*Draft by Claude from Dung's study, 31 Dec 2026, for Dung to edit. Every number below is measured; see `stage5-results.md` for the full tables.*

## Question

YOLO26's one-to-many branch picks its positive cells with task-aligned assignment (TAL): every label gets its top 10 cells by $s^{0.5}\,\text{IoU}^{6}$, whatever the box's size. Probabilistic anchor assignment (PAA; Kim and Lee, 2020) lets each label decide how many: it scores the label's candidate cells, fits a two-component Gaussian mixture to the scores, and keeps the cells on the low-cost side. Does PAA train a better PPE detector head than TAL on R2PPE?

## Method

- **Model.** YOLO26n (Ultralytics 8.4.265) from COCO weights. Layers 0–22 (backbone and neck) are frozen; only the Detect head (layer 23) trains. The one-to-one branch is removed in every cell, so the one-to-many loss keeps a constant weight and every cell is decoded the same way (class-wise NMS).
- **PAA as used here.** Candidates: on each level, the 9 cells inside the box nearest its centre (at most 27). Score: focal loss summed over the 18 classes ($\alpha = 0.25$, $\gamma = 2$) plus $-\log\text{IoU}$, with weight 1. Mixture: 2 components, 10 EM steps, started at the label's minimum and maximum cost. Positives: every candidate whose cost is at or below that of the foreground cell with the highest mixture density, following github.com/kkhoot/PAA; all candidates if fewer than 4 or no foreground cell. Ultralytics' soft targets and its rule for a cell claimed by two labels are kept, so the two assignments differ only in which cells are positive.
- **Design.** 2 × 2: assignment (PAA, TAL) × head start (COCO weights, random weights). In the COCO cells only each level's last class convolution (80 → 18 classes) starts random.
- **Data.** R2PPE (26 videos, 10,034 frames, 18 classes). Five folds of whole recording days; each run trains on the 21 or so videos outside its fold (version A: no frame of a test video is seen in training) and is tested on its fold's videos, so each of the 26 videos is tested once per cell. 20 runs: 4 cells × 5 folds, seed 0, 30 epochs, 640 px, batch 16, on one RTX 3050 laptop GPU.
- **Score.** `last.pt` of each run. Per-video mAP50-95 over the 9 focus classes (gown, glove and mask states), counting a class for a video only if it has at least 20 labelled boxes there. Detections at score ≥ 0.001, NMS IoU 0.7, at most 300 per image. On fold 1, this scoring gave 0.0623 pooled mAP50-95 where Ultralytics' own validation gave 0.0610.
- **Test.** Fixed before any run was scored: the primary comparison is PAA against TAL with the COCO head start, paired by video (n = 26), with an exact Wilcoxon signed-rank test and a 10,000-resample bootstrap interval of the mean difference.

## Results

**Primary.** PAA 0.0760 against TAL 0.0739 mAP50-95: a difference of +0.0021 (95% interval −0.0006 to +0.0052), Wilcoxon p = 0.33. PAA was higher on 14 of 26 videos. This study does not show a difference between PAA and TAL in overall mAP50-95.

**Secondary.** With the random head start: +0.0025 (+0.0005 to +0.0045), p = 0.046, uncorrected. The difference between the two head starts in PAA's advantage (interaction): −0.0004, p = 0.48. Starting the head from COCO weights helped both assignments by about 0.009 mAP50-95 (p ≤ 0.0002).

**Where PAA differs (exploratory, not corrected).** The gain sits in small boxes: on small boxes PAA scored +0.0037 mAP50-95 (+0.0017 to +0.0057; higher on 19 of 24 videos; p = 0.001) and +0.0122 mAP50 (p = 0.0001). Medium (−0.0026) and large (−0.0073) boxes lean the other way, without significance. By class, the clearest gains are gloves: Glove_Absent +0.0093 (higher on all 17 videos that have enough of them) and Glove_Complete +0.0101 (13 of 14). The largest loss is the PAPR hood, a large object present in only 2 videos (pooled AP50-95 0.534 against 0.569).

**Assignment behaviour.** At epoch 30, PAA gave each small label about 3.8 positive cells (TAL 7.5–7.8), medium 7.0–7.5 (TAL 10) and large 9.3–10.1 (TAL 10), and placed 9–14% of its positives at stride 32 against TAL's 2–7%. Within each label, the spread of the class term grew from 0.40 to about 1.23 during training while the box term's stayed near 0.65–0.73, so the class term increasingly decides the split.

**Cost.** PAA's training epochs took 47.5 s against TAL's 41.0 s on fold 1 (16% slower). Inference is unchanged: the assigner runs only in training.

## Limits

- One seed per run: training noise is not measured separately from the assignment effect.
- Only the head trains, on frozen COCO features, for 30 epochs, so absolute scores are low (about 0.07 mAP50-95). The comparison may not carry over to full fine-tuning.
- Removing the one-to-one branch means none of these models is NMS-free like stock YOLO26.
- The size breakdown restricts labels and detections to the same size bucket, which approximates COCO's area ranges.
- Secondary and exploratory p-values are uncorrected.

## Reproducing

No trained weights are published (see `licence-check.md`); `release/README.md` gives the recipe to rebuild them. Code: `ppe/paa.py` (Dung), `plumbing/heads.py`, `runs/train.py head --assign {paa,tal} --init {coco,random} --fold F --epochs 30` (or `--all-videos` for a model trained on every video), `runs/predict.py`, `cli.py score`, `runs/stage5_breakdown.py`. Splits are frozen in `splits/`.

## Credits

R2PPE dataset (CC BY-NC 4.0), https://zenodo.org/doi/10.5281/zenodo.13851664. PAA: Kim and Lee, *Probabilistic Anchor Assignment with IoU Prediction for Object Detection*, ECCV 2020 (arXiv 2007.08103), reference code github.com/kkhoot/PAA. YOLO26 and its training code: Ultralytics (AGPL-3.0).
