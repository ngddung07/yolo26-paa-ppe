# Turn labels into a scored baseline

Stage 1 of 4. Covers PLAN.md stage 2. You write `match` and `average_precision` in `ppe/scoring.py`.

## What changes

A detector returns boxes with confidence scores. To say how good it is, you need one number that rewards finding every labelled box and punishes false alarms. That number is average precision (AP). Every result in this project is an average of the APs you compute here, so an error in this stage would make every later number wrong.

## Work through one concrete case

**Matching.** One image has two labelled boxes. Two detections, sorted by confidence, overlap them like this (IoU, 0 = no overlap, 1 = identical):

| | Label 0 | Label 1 |
|---|---|---|
| Detection 0 (most confident) | 0.8 | 0.6 |
| Detection 1 | 0.7 | 0.2 |

At a threshold of 0.5, detection 0 takes label 0, its best overlap. Label 0 is now used, so detection 1 can only try label 1, and 0.2 is too low. The result is one hit and one miss. Giving label 1 to detection 0 would have made both hits, but the rule never looks ahead.

**Average precision.** Now take four detections with hits 1, 0, 1, 0 and three labelled boxes:

| After detection | Precision | Recall |
|---|---|---|
| 1 | 1/1 | 1/3 |
| 2 | 1/2 | 1/3 |
| 3 | 2/3 | 2/3 |
| 4 | 2/4 | 2/3 |

Read the best precision at each of 101 recall levels: 34 levels (0 to 0.33) give 1, 33 levels (0.34 to 0.66) give 2/3, and the other 34 give 0 because recall never gets there. So AP = (34 + 22) / 101 = 0.554.

## Implement the contract

**`match(ious, thresholds)`** returns a boolean array of shape (T, D).

- `ious` has shape (D, G): D detections, already sorted from most to least confident, and G labelled boxes of the same class in the same image. D or G can be 0.
- For threshold $\tau_t$, go through the detections in order. Let $F$ be the set of labels not used yet at this threshold. Then

$$g^* = \arg\max_{g \in F} \text{IoU}_{dg}, \qquad \text{hit}_{td} = \big[\, \text{IoU}_{dg^*} \ge \tau_t \,\big]$$

- A hit uses up $g^*$. Each threshold keeps its own set $F$.

**`average_precision(hits, n_gt)`** returns an array of shape (T,).

- `hits` has shape (T, N): all detections of one class over all images, sorted from most to least confident. `n_gt` is the number of labelled boxes, at least 1.

$$P_k = \frac{1}{k}\sum_{i \le k} \text{hit}_i, \qquad R_k = \frac{1}{n_{gt}}\sum_{i \le k} \text{hit}_i$$

$$\text{AP} = \frac{1}{101} \sum_{r \in \{0,\, 0.01,\, \dots,\, 1\}} \; \max_{k \,:\, R_k \ge r} P_k$$

The maximum is 0 when no $k$ reaches recall $r$.

Supplied for you: `box_iou` (from your own NMS answer), label loading, and the conversion to YOLO format.

## Verify and inspect

```bash
python3 grade.py --stage 1
```

When it passes, score the authors' own split by copying labels from training frames, with no model at all:

```bash
python3 cli.py leak
```

Before you run it, predict which source scores higher: the nearest training frame of the same video, or a random frame of another video.

## Investigate the failure boundary

- Add a hundred false alarms with confidence 0.01 to a perfect detector. What happens to its AP? Why is that a problem for a real alert system?
- Our AP averages over 101 recall levels. Ultralytics joins the points with straight lines, so its mAP will differ slightly. Compare numbers only when the same code produced both.

## Check yourself

1. Why is matching done separately for each IoU threshold?
2. Why divide by the number of labelled boxes and not by the number of hits?
3. The label-copying score is above 0 on the authors' split. What does that show, and what does it not show about a trained model?

## The real run

This part needs the images, the packages and your approval of each download. See [Real runs](../../../README.md#real-runs). Do these in order:

1. Download and verify the zip, then convert it. Look at 50 images with boxes drawn on them.
2. While looking, check whether videos in different folds share a session. If they do, change `FOLDS` in `plumbing/labels.py` **before** any training.
3. Overfit 20 images. If the model cannot memorise them, the data pipeline is broken.
4. Time one epoch at 640 and 960 pixels, then fill in `configs/experiment.yaml`.
5. Train the baseline with whole videos held out, and look at the score and the total time estimate before approving stage 2's runs.

## References

- [COCO detection evaluation](https://cocodataset.org/#detection-eval)
- [R2PPE paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11742010)
