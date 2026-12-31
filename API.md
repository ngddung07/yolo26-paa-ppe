# API contract

All boxes are `x1, y1, x2, y2` in pixels of the 1920×1080 original, unless stated. Classes are 0 to 17 (`NAMES` in `plumbing/labels.py`). D = detections, G = labelled boxes, T = thresholds.

| Function | Input | Output |
|---|---|---|
| `scoring.match(ious, thresholds)` | (D, G) floats, sorted by confidence; T floats | (T, D) booleans |
| `scoring.average_precision(hits, n_gt)` | (T, N) booleans, sorted by confidence; integer ≥ 1 | (T,) floats |
| `experiment.make_split(frames, fold_videos, seed)` | frame names, video names, integer | dict with lists `a_train`, `b_train`, `test` |
| `experiment.bootstrap_interval(differences, resamples, seed)` | (V,) floats, integers | `(mean, low, high)` |
| `detector.decode(raw, conf)` | (4 + C, N) floats: centre x, centre y, width, height, class scores | (M, 4) boxes, (M,) scores, (M,) classes |
| `detector.classwise_nms(boxes, scores, classes, iou_threshold)` | (M, 4), (M,), (M,), float | kept indices, highest score first |
| `failures.sort_errors(ious, det_classes, gt_classes)` | (D, G) floats, (D,), (G,) | (D,) strings, (G,) booleans |
| `failures.low_contrast(image, factor)` | `uint8` image, float from 0 to 1 | `uint8` image, same shape |
| `paa.candidates(centres, levels, gt_boxes, in_box, k)` | (A, 2) pixels, (A,) levels 0–2, (N, 4), (N, A) booleans, integer | (N, A) booleans |
| `paa.score(logits, gt_classes, ious, alpha, gamma)` | (N, K, C) logits, (N,) classes, (N, K) IoUs in (0, 1] | (N, K) class cost, (N, K) box cost |
| `paa.fit_gmm(x, valid, steps, reg)` | (N, K) costs, (N, K) booleans | means, variances, weights, each (N, 2) |
| `paa.positives(x, valid, steps, min_candidates, reg)` | (N, K) costs, (N, K) booleans | (N, K) booleans |

The `paa` functions take and return PyTorch tensors, on any device, and keep the dtype they are given. N = labels in the batch, A = grid cells, K = candidates per label (at most 27).

## Files

- **Detections, `.npz`:** `frames` (names), `counts` (detections per frame), and `boxes`, `scores`, `classes` joined in that order. Use `save_detections` and `load_detections`.
- **Splits, `splits/foldN.json`:** the output of `make_split`.
- **Score table, `.json`:** `{video: {"map", "map50", "classes": {name: AP50-95}}}`. A class counts only with at least 20 labelled boxes in that video's frames. `map` is `null` if no class qualifies.
