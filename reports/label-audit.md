# R2PPE label audit

28 Dec 2026. **Decision: go.** The labels support the seen-video versus unseen-video experiment. This covers labels only; no image has been viewed yet.

## Split leakage

| Check | Result |
|---|---|
| Images in the authors' split | 8,027 train, 2,007 test, no shared files |
| Videos that appear in both train and test | **26 of 26** |
| Test frames with a training frame 1 step away | **96.3%** |
| Largest gap from a test frame to a training frame | 4 steps |

Frames are sampled about once per second, so 1 step is about 1 second.

**No-model check:** copy the labels from another training frame and score them against the test frame (same class, IoU of at least 0.5).

| Labels copied from | F1 |
|---|---|
| Nearest frame, same video | **0.383** |
| Random frame, same video | 0.087 |
| Random frame, different video | 0.007 |

This shows the split is by frame and that neighbouring frames carry real information about the test labels. It does not show how much a trained detector gains from that. The experiment measures that.

## Labels

- All 10,034 images map to one of 26 videos by file name.
- There are 18 classes: 17 PPE classes plus Head.
- All 9 focus classes (gown, glove and mask states) appear in at least 15 videos.
- 31 of 123,751 boxes have zero width or height. Drop them before training.
- No boxes fall outside the image, and there are no exact duplicates.
- Five classes are weak for testing on unseen videos: PAPR (2 videos), Goggles (4), Prescription Glasses (5), Face Shield Incomplete (6) and Safety Glasses (9, with half its boxes in one video). Report them separately from the main result.

## Folds for the experiment

Whole videos only. Every fold has at least 20 boxes of every focus class.

| Fold | Images | Videos |
|---|---|---|
| 1 | 2,008 | bed_sim_3, move_sim_1, move_sim_7, move_sim_papr, move_sim_papr_gi |
| 2 | 2,009 | bed_sim_donning_doffing, move_sim_4, move_sim_5, move_sim_gg, move_sim_gg2 |
| 3 | 2,008 | bed_sim_n95, move_sim_2, move_sim_6, move_sim_fi, move_sim_sg |
| 4 | 2,006 | clinical_simulation_2, clinical_simulation_5, move_sim_3, move_sim_8, move_sim_pg |
| 5 | 2,003 | bed_sim_1, bed_sim_2, bed_sim_ma, clinical_simulation_1, clinical_simulation_3, clinical_simulation_4 |

The two `papr` videos and the two `gg` videos are kept together because their names suggest shared sessions. Check this, and look for other related videos, once the images are available. Since both PAPR videos are in fold 1, PAPR cannot be tested on an unseen video.

## Reproduce

```bash
python3 scripts/audit_labels.py data/annotations reports/label-audit.json
```

The script picked random frames in an order that changed between runs, so the "random frame, same video" row varied from 0.077 to 0.093. The order is now fixed, and 0.087 is the repeatable value (corrected 29 Dec 2026).

Source: [R2PPE on Zenodo](https://zenodo.org/doi/10.5281/zenodo.13851664), CC BY-NC 4.0. The `annotations.zip` checksum matched.
