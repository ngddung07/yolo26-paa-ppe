# Explain the failures

Stage 4 of 4. Covers PLAN.md stage 5. You write `sort_errors` and `low_contrast` in `ppe/failures.py`.

## What changes

mAP says how often the detector is wrong, not how. For a compliance system the kind matters: a missed bare face is a safety problem, while a slightly shifted box is not. In this stage every error gets a name, and you test the same models on images that are harder to see.

## Work through one concrete case

One image has four labelled boxes with classes A, B, A, A. Five detections, all of class A and sorted by confidence, overlap them like this:

| Detection | Best overlap | Kind |
|---|---|---|
| 0 | label 0 (A), 0.8 | correct |
| 1 | label 0 (A), 0.7, already used | duplicate |
| 2 | label 1 (B), 0.6 | wrong class |
| 3 | label 2 (A), 0.3 | wrong location |
| 4 | label 3 (A), 0.05 | background |

Label 3 is **missed**: nothing explains it. Labels 1 and 2 are not counted as missed, because the wrong-class and wrong-location errors already account for them.

**Low contrast.** An image with values 0, 0, 0, 200, 100, 60 has mean 60. With factor 0.5, each value moves halfway to the mean: 30, 30, 30, 130, 80, 60.

## Implement the contract

**`sort_errors(ious, det_classes, gt_classes)`** returns `(kinds, missed)`: one string per detection, and one boolean per labelled box.

- `ious` has shape (D, G), now over **all** classes in one image. Detections are sorted from most to least confident. D or G can be 0.
- First find the correct detections, with the matching rule from stage 1 at IoU 0.5, between boxes of the same class only.
- Then give each remaining detection $d$ the first kind that applies:

| Order | Condition | Kind |
|---|---|---|
| 1 | $\max_{g:\, c_g = c_d} \text{IoU}_{dg} \ge 0.5$ | `duplicate` |
| 2 | $\max_{g:\, c_g \ne c_d} \text{IoU}_{dg} \ge 0.5$ | `wrong class` |
| 3 | $\max_{g:\, c_g = c_d} \text{IoU}_{dg} \ge 0.1$ | `wrong location` |
| 4 | otherwise | `background` |

- A label is missed if no correct detection took it and it is not the $\arg\max$ of any `wrong class` or `wrong location` detection.

PLAN.md lists four kinds of error. `duplicate` is added here, because otherwise a second box on the same object would have to be counted as something it is not.

**`low_contrast(image, factor)`** returns a `uint8` image of the same shape. With $\bar{x}$ the mean over all pixels and channels:

$$x' = \text{round}\big(\bar{x} + f \, (x - \bar{x})\big)$$

## Verify and inspect

```bash
python3 grade.py --stage 4
```

Then grade everything and save the evidence:

```bash
python3 grade.py --all --report completion.json
```

## Investigate the failure boundary

- Raise the confidence limit from 0.25 to 0.6 with `--conf`. Which kinds shrink, and which grows?
- Pick 20 "background" errors from a real run and look at them. Some may be real objects that the labellers missed.

## Check yourself

1. Why are correct detections found before any error is named?
2. A model often calls "Mask_Incomplete" a "Mask_Absent". Is that a serious error for a compliance system? What about the reverse?
3. Low contrast lowers the score. Does that prove the model would fail in a dark cleanroom?

## The real run

1. Sort at least 100 real errors and break them down by class, box size and the `isdense` label with `python3 cli.py errors`.
2. Predict again with `--degrade grey` and `--degrade low-contrast`, without retraining, and score the results.
3. Write the results, the failures and the limits into the README.

## Going further

PLAN.md stage 6 turns detections into compliance alerts, which matters most for the Seagate role. Stage 7 measures 8-bit models.

## References

- [TIDE: a general toolbox for identifying object detection errors](https://arxiv.org/abs/2008.08115), the source of these error kinds, simplified here
