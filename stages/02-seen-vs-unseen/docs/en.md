# Measure the seen-video gap

Stage 2 of 4. Covers PLAN.md stage 3. You write `make_split` and `bootstrap_interval` in `ppe/experiment.py`.

## What changes

This is the main experiment. You train two versions of the same model. Version A has never seen the test videos. Version B has seen other frames from them. Everything else is the same, so a difference in score can only come from having seen the video, or from chance. The split controls the first part and the interval measures the second.

## Work through one concrete case

Four videos: `cam_a` (5 frames), `cam_b` (4), `cam_c` (6) and `cam_d` (20). The fold is `cam_a` and `cam_b`.

| Set | Built from | Frames |
|---|---|---|
| O | every frame of `cam_c` and `cam_d` | 26 |
| seen half | a random half of each fold video, rounded down: 2 + 2 | 4 |
| test half | the remaining frames of each fold video: 3 + 2 | 5 |
| A trains on | all of O | 26 |
| B trains on | the seen half, plus 22 random frames of O | 26 |

The seen half gives version B its look at the test videos. PLAN.md calls it "swap", because these frames replace the same number of frames from O.

If B kept all of O, it would train on 30 frames. A better score could then come from having more data.

## Implement the contract

**`make_split(frames, fold_videos, seed)`** returns `{"a_train": [...], "b_train": [...], "test": [...]}`, three lists of frame names. `video(frame)` gives a frame's video name.

For a fold video $v$ with $n_v$ frames, a random $\lfloor n_v / 2 \rfloor$ go to the seen half $S$ and the rest to the test half. With $O$ the frames of all other videos:

$$A = O, \qquad B = S \cup O', \qquad O' \subset O \text{ random}, \; |O'| = |O| - |S|$$

The same seed must give the same split, even if `frames` or `fold_videos` arrive in a different order.

**`bootstrap_interval(differences, resamples, seed)`** returns `(mean, low, high)`.

`differences` holds one number per video: $d_v = \text{mAP}_v(A) - \text{mAP}_v(B)$. For each resample $b$, draw $V$ videos with replacement from the $V$ videos:

$$m_b = \frac{1}{V} \sum_{j=1}^{V} d_{v_{bj}}, \qquad v_{bj} \sim \text{Uniform}\{1, \dots, V\}$$

The mean is the plain mean of $d$. The interval runs from the 2.5% to the 97.5% quantile of the $m_b$.

Supplied for you: the per-video scores (using your stage 1 code), the Wilcoxon test, and `check_split`, which stops a run if a test video or test frame leaks or the sizes differ.

## Verify and inspect

```bash
python3 grade.py --stage 2
```

Then run the full comparison on the real labels, using copied labels in place of a model:

```bash
python3 cli.py dry-run
```

Check the printed sizes against the table in PLAN.md. This run tests the machinery only. A gap is guaranteed here, because version B copies from the test video itself. It says nothing about how large the gap is for a trained detector.

## Investigate the failure boundary

- Move one test frame into `b_train` and call `check_split`. Which message do you get?
- Resample images instead of videos and compare the interval widths. Neighbouring frames look almost the same, so the narrower interval is wrong. Explain why to someone who prefers it.

## Check yourself

1. Why does version B drop some frames of O?
2. The sample size is at most 26, not 10,034. Why?
3. Suppose the interval is −0.03 to 0.01. What can you say, and what can you not say?

## The real run

Do not start this without your yes to a measured time estimate.

1. Freeze the folds once with `python3 cli.py splits`, then commit `splits/`.
2. Run 10 trainings: 5 folds × 2 versions, all with seed 0 (Dung's decision, 31 Dec 2026).
3. Score `last.pt`, never `best.pt`. Report mAP50-95, mAP50 and per-class AP.
4. A small or zero difference is a valid result. Do not tune until a gap appears.

## References

- [Wilcoxon signed-rank test, SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) (the supplied version was checked against it)
