# Run your own NMS inside YOLO

Stage 3 of 4. Covers PLAN.md stage 4. You write `decode` and `classwise_nms` in `ppe/detector.py`. Your `nms` from the course is in `dung_nms.py`, copied unchanged.

## What changes

YOLO proposes thousands of boxes per image, many of them on the same object. So far a library has cleaned them up. In this stage your own non-maximum suppression (NMS) does it, and you show that the result is the same.

## Work through one concrete case

**Decoding.** Raw output has one column per proposal: centre x, centre y, width, height, then one score per class. Take the column

`[100, 50, 40, 20, 0.9, 0.3, 0.02]`

The corners are 100 ± 20 and 50 ± 10, so the box is (80, 40, 120, 60). With a confidence limit of 0.25, classes 0 and 1 pass and class 2 does not. That gives **two** detections with the same box: class 0 at 0.9 and class 1 at 0.3.

**Suppressing.** Three identical boxes have scores 0.6, 0.9 and 0.8, and classes 4, 7 and 4. The 0.8 box removes the 0.6 box because both are class 4. The 0.9 box is class 7, so it affects neither. The kept indices, best first, are 1 and 2.

In this dataset boxes of different classes often overlap almost completely: a mask sits inside a head box. NMS that ignores class would delete correct detections.

## Implement the contract

**`decode(raw, conf)`** returns `(boxes, scores, classes)` with shapes (M, 4), (M,) and (M,).

- `raw` has shape (4 + C, N): N proposals and C classes. The scores are already between 0 and 1.
- There is one detection for every pair of proposal $n$ and class $c$ whose score $s_{cn}$ is strictly above `conf`. Any order is fine.

$$(x_1, y_1, x_2, y_2) = \left(c_x - \tfrac{w}{2},\; c_y - \tfrac{h}{2},\; c_x + \tfrac{w}{2},\; c_y + \tfrac{h}{2}\right)$$

- If nothing passes, `boxes` still has shape (0, 4).

**`classwise_nms(boxes, scores, classes, iou_threshold)`** returns the kept indices into the original arrays, as integers, from highest to lowest score. For equal scores, the lower index comes first. Call your `nms` once per class. With no boxes, return an empty integer array.

YOLO26 can also run without NMS (`nms=False`), using a second output head. We use its default head, which needs NMS. `decode_grid` in `dung_nms.py` is for older anchor-based models, so leave it alone.

## Verify and inspect

```bash
python3 grade.py --stage 3
```

The tests compare your result with the definition of NMS on 20 sets of random boxes.

## Investigate the failure boundary

- Your `nms` keeps a box whose IoU **equals** the threshold. `torchvision` does too. What would change if one used `>=`?
- mAP is computed with a confidence limit of 0.001, so far more boxes reach your NMS than in normal use. Estimate how the running time grows with the number of boxes.

## Check yourself

1. Why does `decode` allow one proposal to give two detections?
2. Two people stand close together and both have "Mask_Absent" boxes with IoU 0.75. What happens at a threshold of 0.7?

## The real run

1. Save detections twice from the same `last.pt`, with `--nms torchvision` and `--nms own`. The second command also compares both methods on every image.
2. Score both files with `python3 cli.py score`. The mAP values should match.
3. Report how many images differed, and the time per image. Equal scores can be ordered differently by the two methods, so look at any differing image before calling it a bug.

## References

- [torchvision.ops.nms](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html)
- [YOLO26 heads and NMS](https://docs.ultralytics.com/models/yolo26/)
