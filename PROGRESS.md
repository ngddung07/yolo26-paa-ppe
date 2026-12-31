# Progress

## Decisions (Dung, 29 Dec 2026)

| Question | Answer |
|---|---|
| Who writes the code? | Dung writes the core in `ppe/`. Claude writes the rest and tutors. |
| Downloads | Approved on 29 Dec 2026: packages (installed, 6.0 GB in `.venv`, pinned in `requirements.lock`), `yolo26n.pt` (5,544,453 bytes, SHA-256 `9b09cc8b…8ad4fef`) and `images.zip` (34.5 GB, downloading into `data/`). Ask before deleting the zip. |
| Publishing | Local git only. Ask before creating a GitHub repository, pushing or posting. |
| GPU | Short runs only: overfit 20 images, and time one epoch at 640 and 960. The main experiment needs a measured estimate and a separate yes. |

## Stages

| Stage | Code | Grader result | Real run | Date | Note |
|---|---|---|---|---|---|
| 01-label-to-score | Done, by Dung | Stage 1 pass (14 tests) | Waiting for downloads | 29 Dec 2026 | With total hits as the denominator, AP "is one even though only one labelled box was detected out of 50" |
| 02-seen-vs-unseen | Done, by Dung | Stages 1-2 pass (28 tests) | Waiting for downloads and a measured time estimate | 29 Dec 2026 | Equal training sizes, because otherwise "more training data could cause the higher score, not seeing the video" |
| 03-own-nms | Done, by Dung | Stages 1-3 pass (37 tests) | Waiting for a trained model | 29 Dec 2026 | Two close bare faces at IoU 0.75: "the 0.6 box is suppressed, one bare face is missed" |
| 04-explain-failures | Done, by Dung | All 4 stages pass (51 tests); `completion.json` | Waiting for a trained model | 29 Dec 2026 | Low contrast is not a dark cleanroom: "real low light adds noise and blur too" |

Every stage's core code is written and graded. Nothing has been run on real images.

## To revisit

- A 95% interval is about the true mean. One that contains 0 does not prove there is no gap.
- When reporting real errors, also count non-compliant labels detected as a compliant class. mAP weighs every error the same.

## Next

The real runs, in the order of stage 1's "The real run". The first step needs Dung's yes to the downloads.

## Extension: assignment study (agreed 30 Dec 2026)

Dung's proposal: replace the one-to-many branch's task-aligned assignment with probabilistic anchor assignment (PAA, arXiv 2007.08103; reference code github.com/kkhoot/PAA). Design: 2 × 2 (task-aligned or PAA; head from COCO or random weights), 3 seeds per cell, frozen backbone and neck, fold 1 version A. Dung writes the assigner's four parts (candidates, score, mixture fit, positives and targets); Claude writes the plumbing, only after Dung has seen the design suggestions. Open: whether to drop the one-to-one branch in all cells.

Checked 30 Dec 2026 (Ultralytics 8.4.265, `DetectionModel.load`): with 18 classes, the whole backbone, neck and box branch are copied from COCO, and the class branch keeps COCO's hidden width (80, not the 64 an 18-class model would get) with its hidden layers copied. Only each level's last class conv (80 → 18) is new: random weights and a prior bias of log(5 / 18 / cells), −10.0 at stride 8. No R2PPE class name matches a COCO name, so no rows are remapped. 696 of 708 tensors transfer. The random-weights cells must therefore re-initialise this same 80-wide head, not build one from the YAML.

Decided 30 Dec 2026: λ = 1 and the reference's score (sigmoid focal loss over all classes, α 0.25, γ 2, plus −log IoU), the spec's candidate rule (Option A, 9 nearest in-box cells per level), and dropping the one-to-one branch in all cells. Stage 5 built: `ppe/paa.py` contract (4 functions, Dung writes them), 19 tests including comparisons with scikit-learn 1.10.0 (installed for this), the reference, `plumbing/heads.py` and `runs/train.py head|head-smoke`. Checked: the reference passes; 10 deliberately broken copies each fail at least one test; all four cells ran 2 epochs on made-up images with the reference, passed the startup checks, and left the frozen layers unchanged. Not checked: any run on R2PPE. Grade stages 1–5 with `.venv/bin/python`.

Measured on the labels: 31.4% of Glove_Complete boxes overlap another Glove_Complete box in the same frame (15.0% share over a quarter of the smaller box); Glove_Absent 11.8%; every other class 3.6% or less.

## Images (30 Dec 2026)

images.zip verified (34,458,248,877 bytes, MD5 acadd2b1…bd3181), converted to 10,034 JPEGs at 1280 px plus labels (2.5 GB, `outputs/data`). The session ended mid-join; the join was finished from the 43 whole chunks already written, with the same MD5 check. C: has 15 GB free; the zip is kept until Dung says otherwise.

Checked by eye on 50 drawn frames: boxes sit on the right people at the right scale; heads are blurred.

Found, not yet acted on (`splits/` does not exist yet, so FOLDS can still change):
- **Sessions.** The on-screen timestamps put the 26 videos on 13 recording days. Only 5 days have one video. Every fold's test videos share a day, and often a continuous recording, with training videos in other folds: for example move_sim_1 (fold 1) ends at 13:09:35 on 17 Feb 2023 and bed_sim_donning_doffing (fold 2) starts at 13:09:52; move_sim_pg, fi, gg and sg (folds 2-4) run back to back on 19 Oct 2023; move_sim_papr_gi, bed_sim_2, move_sim_8 and move_sim_gg2 (folds 1, 5, 4, 2) are all on 27 Aug 2024. gg / gg2 and papr / papr_gi are on different days.
- **Labelling scope differs by video.** Gloves are labelled at 0.0-0.1 per frame in 10 videos (bed_sim_2, bed_sim_3, move_sim_8, fi, gg, gg2, papr, papr_gi, pg, sg) though hands are visible; move_sim_papr has 0.25 gowns per frame while gowns are worn. Fold 1's test videos have glove labels only in move_sim_1 and move_sim_7.

Folds changed 30 Dec 2026 (Dung): whole recording days in date order, 2 or 3 days per fold, frame counts left uneven: 2,115 / 1,671 / 1,569 / 2,273 / 2,406. Of the 10 date-ordered cuts, this one (2-3-3-3-2 days) is the most even; all 10 keep every weak class in every fold's training set. Both PAPR videos are now in different folds (4 and 5). The old video folds from the label audit (`reports/label-audit.*`) are superseded. `cli.py leak` and `cli.py dry-run` rerun: the dry run scores all 26 videos.
Dung accepted the day folds on 30 Dec 2026.
Splits frozen 30 Dec 2026 with Dung's make_split, seed 0: A = B = 7,919 / 8,363 / 8,465 / 7,761 / 7,628 training frames; test 1,058 / 836 / 785 / 1,138 / 1,205 frames.

Stage 5, 30 Dec 2026: at Dung's request, Claude fixed the loop of Dung's `candidates` in `ppe/paa.py` (marked in its docstring): column slicing `[:, :k]`, `topk(..., largest=False)` capped at the level's cell count, level-relative indices mapped back with the level's columns, and a per-row write. Dung's distances and `inf` masking are unchanged. The 4 `Candidates` tests pass. `score`, `fit_gmm` and `positives` are still Dung's to write.
- 30 Dec 2026: Dung wrote `score` (3 tests passing). At Dung's request, Claude then rewrote its body with a one-hot `targets` tensor: one sign flip, softplus for -log p_t and sigmoid for 1 - p_t. The tests still pass, and the GPU matches the CPU.
- 31 Dec 2026: at Dung's request, the one-hot rewrite was undone. `score` is Dung's own version again (3 tests passing, GPU matches CPU).
- 31 Dec 2026: stage 5 passes 19/19 with Dung's `ppe/paa.py` (`score`, `fit_gmm`, `positives` by Dung; the `candidates` loop fixed by Claude as noted above). `positives` gives the same result on the GPU as on the CPU (256 labels × 27 slots).
- 31 Dec 2026: head smoke test with Dung's `ppe/paa.py` (no `--solution`), all 4 cells, 2 epochs on 16 synthetic 160 px images, 10–13 s each. All startup checks passed (o2o removed; COCO cells 96 head tensors equal to COCO, random cells 0; 78 frozen BatchNorm layers in eval). Final losses finite in every cell. Positives per label in epoch 2: PAA 4.3–5.0 (small) and 7.4–7.5 (medium); TAL 8.9 and 10.0. PAA EM fallback rate 0, no-candidate rate 0 everywhere. Logs: `outputs/smoke_dung_*.log`.
- 31 Dec 2026: timed one head-only epoch, PAA + COCO start, fold 1 version A (7,919 frames), seed 0, 640 px, batch 16, RTX 3050 6 GB: 47.5 s of training (495 batches, 10.4 it/s), 63.5 s wall clock including start-up, the first label cache and the final validation. GPU memory 0.67 GB. All startup checks passed. Epoch diagnostics: positives per label 3.8 (small) / 7.5 (medium) / 9.1 (large) over 81,760 labels; positive share P3/P4/P5 = 0.62/0.31/0.06; EM fallback rate 0.0002; no-candidate rate 0. TAL is not timed yet. Log: `outputs/head_paa_coco_seed0_e1.log`.
- 31 Dec 2026: timed one head-only epoch, TAL + COCO start, same settings: 41.0 s of training (12.1 it/s), 57.5 s wall clock. GPU memory 0.62 GB. All startup checks passed. Positives per label 7.5 / 10.0 / 10.0 (small/medium/large); share P3/P4/P5 = 0.70/0.28/0.02. PAA's epoch is 6.5 s (16%) slower. Estimate for the 12 runs (6 PAA, 6 TAL, about 16 s start-up each): 4.5 h at 30 epochs, 7.4 h at 50, 14.8 h at 100. Log: `outputs/head_tal_coco_seed0_e1.log`.
- 31 Dec 2026, Dung's decision: one seed (seed 0) for every run, in the main experiment and in the assignment study; no extra seeds. The main experiment is now 10 runs (5 folds × 2 versions). Still open for the assignment study: fold 1 only (4 runs, 5 test videos) or all 5 folds (20 runs, 26 test videos). Note: "fold 1" means fold 1's split, training on the 21 videos outside fold 1 (7,919 frames in version A) and testing on fold 1's 5 videos (1,058 frames).
- 31 Dec 2026, Dung's decisions: the assignment study runs on all 5 folds (version A, seed 0): 4 cells × 5 folds = 20 runs, so all 26 videos are tested; 30 epochs per run. `runs/train.py head` now takes `--fold` (run names `head_{assign}_{init}_fold{F}_seed0_e{E}`); training lists 7,919 / 8,363 / 8,465 / 7,761 / 7,628 frames. Estimate from the measured epochs, scaled by frames: about 7.6 h for the 20 runs; the pilot (PAA + COCO, fold 1, 30 epochs) about 24 min. `head_runs_approved` stays false until Dung's yes.
- 31 Dec 2026, pilot (Dung's yes): PAA + COCO, fold 1 version A, seed 0, 30 epochs: 22.6 min wall clock (1,326 s of training, 44.2 s per epoch on average; mosaic closes for the last 10 epochs). Train losses fell steadily and were flattening: box 2.25 → 1.92, cls 3.28 → 1.45. Diagnostics stayed stable: positives per label about 3.6–3.8 small, 7.1–7.5 medium, 8.3–10.1 large; no-candidate rate 0; EM fallback rate 0.5% with mosaic, 0.01–0.02% without. The within-label spread of the class term grew from 0.40 to 1.23 while the box term's stayed at 0.65–0.73, so by the end the class term drives the split more. The pilot's run is one of the 20 (`head_paa_coco_fold1_seed0_e30`). Estimate for the other 19, from the pilot's per-frame time and the TAL/PAA ratio of the one-epoch timings: about 6.7 h. Not scored yet. Log: `outputs/head_paa_coco_fold1_seed0_e30.log`.
- 31 Dec 2026, Dung's decision, made before any run was scored: the primary comparison is PAA vs TAL with the COCO head start (per-video mAP50-95 over the 9 focus classes, paired by video across all 5 folds; exact Wilcoxon and bootstrap interval). PAA vs TAL with the random start, and the interaction, are secondary. Scoring order: the pilot first (to test the scoring path), then the other 19 runs.
- 31 Dec 2026: all 20 stage 5 runs finished (exit 0, 30 epochs, startup checks passed) and were scored on their folds' test videos; the scoring path matched Ultralytics' own validation on the pilot. Primary result (PAA vs TAL, COCO start, n = 26 videos): mAP50-95 0.0760 vs 0.0739, +0.0021 (95% bootstrap −0.0006 to +0.0052), Wilcoxon p = 0.33. Full tables in `reports/stage5-results.md`. `head_runs_approved` set back to false.
- 31 Dec 2026, release run (Dung's yes, "Yes, train it"): PAA + COCO head on all 26 videos (10,034 frames), seed 0, 30 epochs, 29.4 min. Exit 0; startup checks passed; train losses box 2.33 → 2.01, cls 3.16 → 1.43; epoch-30 positives per label 3.8 / 7.2 / 10.1 (small/medium/large), EM fallback 0.03%. `last.pt` 5,115,165 bytes, SHA-256 7e32b216…de6a1e; it loads in plain Ultralytics (18 classes, one-to-one branch absent, so it needs NMS) and detects on sample frames. It has no held-out video, so it has no score of its own; the fold-wise results stand for it. Not published. `head_runs_approved` set back to false.
- 31 Dec 2026, Dung's decision after the licence check: publish no trained weights; release the code (AGPL-3.0, `LICENSE` added from Ultralytics' copy of the licence text), the write-up and the recipe (`release/README.md`, which replaces the draft model card). Nothing is published yet: creating a repository and pushing each need Dung's yes.
