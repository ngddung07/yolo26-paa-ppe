# Stage 5 results: PAA against task-aligned assignment

Measured 31 Dec 2026. Head only (layer 23) trained; backbone and neck frozen. Version A, all 5 folds, seed 0, 30 epochs, 640 px, batch 16, one-to-one branch removed in every cell. Each run is scored with its `last.pt` on its own fold's test videos, so each of the 26 videos is tested once per cell. Score: per-video mAP50-95 over the 9 focus classes (a class counts for a video if it has at least 20 labelled boxes there); no video was left out. Detections: one-to-many output, score ≥ 0.001, class-wise NMS at IoU 0.7, at most 300 per image.

The scoring path was checked on the pilot (PAA + COCO, fold 1): pooled over fold 1's 1,058 test frames, our mAP50-95 was 0.0623 and mAP50 0.1822; Ultralytics' own validation on the same frames and settings gave 0.0610 and 0.1787, with per-class values close.

## Primary comparison (fixed before scoring)

PAA vs task-aligned, head from COCO weights, paired by video (n = 26):

| | PAA | Task-aligned | PAA − TAL | 95% bootstrap interval | Wilcoxon p |
|---|---|---|---|---|---|
| mAP50-95 | 0.0760 | 0.0739 | +0.0021 | −0.0006 to +0.0052 | 0.33 |

PAA scored higher on 14 of 26 videos. The largest single difference is `bed_sim_1` (+0.0296); the others lie between −0.0101 and +0.0093.

## Secondary comparisons

| Comparison (n = 26) | Mean A | Mean B | A − B | 95% interval | p |
|---|---|---|---|---|---|
| PAA vs TAL, random start, mAP50-95 | 0.0671 | 0.0646 | +0.0025 | +0.0005 to +0.0045 | 0.046 |
| Interaction: (PAA − TAL) COCO − (PAA − TAL) random | 0.0021 | 0.0025 | −0.0004 | −0.0036 to +0.0033 | 0.48 |

## Descriptive (not planned as tests)

| Comparison (n = 26) | Mean A | Mean B | A − B | 95% interval | p |
|---|---|---|---|---|---|
| PAA vs TAL, COCO start, mAP50 | 0.2215 | 0.2095 | +0.0120 | +0.0029 to +0.0233 | 0.013 |
| PAA vs TAL, random start, mAP50 | 0.1995 | 0.1910 | +0.0085 | +0.0025 to +0.0148 | 0.016 |
| COCO vs random head start, PAA | 0.0760 | 0.0671 | +0.0089 | +0.0049 to +0.0132 | 0.0002 |
| COCO vs random head start, TAL | 0.0739 | 0.0646 | +0.0093 | +0.0065 to +0.0127 | < 0.0001 |

## Training diagnostics, epoch 30 (range over the 5 folds)

| | Positives per label, small / medium / large | Share at P5 | EM fallback |
|---|---|---|---|
| PAA | 3.81–3.88 / 6.95–7.48 / 9.27–10.06 | 0.086–0.137 | 0.01–0.05% |
| Task-aligned | 7.54–7.76 / 10.00 / 10.00 | 0.024–0.072 | — |

## Breakdown by class and box size (exploratory)

From the saved detections and scores, no new runs (`runs/stage5_breakdown.py`, numbers in `stage5-breakdown.json`). These comparisons were not planned before scoring and are not corrected for multiple testing (9 classes × 2 head starts, 3 sizes × 2 metrics × 2 head starts).

**By box size.** Sizes are COCO's small / medium / large in 640-px training pixels (areas below 96² and 288² in the 1920 × 1080 labels). Labels and detections are both restricted to the size bucket, which approximates COCO's area ranges rather than reproducing its ignore rule. Per-video mAP over focus classes with at least 20 boxes of that size in the video; 21,260 small, 7,847 medium and 3,069 large focus-class boxes in the 26 test videos.

| COCO start, PAA − TAL | Videos | PAA | TAL | Difference | 95% interval | PAA wins | p |
|---|---|---|---|---|---|---|---|
| small, mAP50-95 | 24 | 0.0517 | 0.0480 | +0.0037 | +0.0017 to +0.0057 | 19 | 0.0012 |
| small, mAP50 | 24 | 0.1540 | 0.1418 | +0.0122 | +0.0071 to +0.0174 | 22 | 0.0001 |
| medium, mAP50-95 | 25 | 0.0815 | 0.0840 | −0.0026 | −0.0073 to +0.0026 | 9 | 0.22 |
| large, mAP50-95 | 15 | 0.0769 | 0.0842 | −0.0073 | −0.0182 to +0.0033 | 6 | 0.28 |

With the random start the pattern is the same and weaker: small +0.0027 (p = 0.056), medium −0.0004, large −0.0040.

**By class, COCO start** (per-video AP50-95, videos with at least 20 boxes of the class):

| Class | Videos | PAA − TAL | 95% interval | PAA wins | p |
|---|---|---|---|---|---|
| Glove_Absent_ha | 17 | +0.0093 | +0.0063 to +0.0126 | 17 | 0.00002 |
| Glove_Complete_hc | 14 | +0.0101 | +0.0042 to +0.0150 | 13 | 0.007 |
| Mask_Absent_ma | 10 | +0.0008 | +0.0002 to +0.0016 | 9 | 0.027 |
| the other 6 focus classes | 12–17 | −0.0021 to +0.0022 | all include 0 | | ≥ 0.23 |

Pooled over all 26 test videos, the largest loss is PAPR_pr (not a focus class; 1,623 boxes in only 2 videos): AP50-95 0.534 against 0.569 (COCO start) and 0.447 against 0.484 (random start).

**What this shows.** PAA's small overall gain comes from small boxes, mostly gloves. Medium and large boxes show no gain and lean the other way, without reaching significance. A possible reason, not tested here: for small boxes PAA picks about half as many positives as TAL (3.8 against 7.6), keeping the better-scoring cells, while for large boxes both pick about 10.

## Limits

- One seed per run, so training noise is not measured separately from the assignment effect.
- Absolute scores are low (mAP50-95 about 0.07): only the head trains, on frozen COCO features.
- Training losses are not comparable between assignments, because each assignment computes its loss over different positive cells.
- The secondary and descriptive p-values are not corrected for multiple comparisons.

Files: per-cell tables `stage5-cell_*.json` and every comparison `stage5-comparisons.json` in this folder; detections and per-run scores in `outputs/dets/` and `outputs/scores/` (not committed).
