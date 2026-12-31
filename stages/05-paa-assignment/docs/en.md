# Stage 5: Replace YOLO26's assignment with PAA

**Your code:** `ppe/paa.py`, four functions. **Supplied:** `plumbing/heads.py` puts them inside Ultralytics' training, and `runs/train.py head` runs the study. The design comes from Dung's spec, `docs/paa-spec.txt`, and the reference code at github.com/kkhoot/PAA.

## The question

During training, every labelled box needs some grid cells that are told "predict me". Choosing them is called *assignment*. YOLO26's one-to-many branch uses task-aligned assignment: for each label it ranks the cells inside the box by

$$t = s^{0.5} \cdot \text{IoU}^{6}$$

and takes the best 10. Every label gets 10, whether it is a fingertip of glove or a whole gown.

Probabilistic anchor assignment (PAA, Kim and Lee, 2020) lets the data decide the number. For each label it scores its candidate cells, fits a mixture of two Gaussians to the scores, and keeps the cells that fall on the good side.

The study is 2 × 2, run on all 5 folds in version A with one seed (0): 20 runs, so every one of the 26 videos is tested once (Dung's decisions, 31 Dec 2026). Only layer 23, the head, trains:

| | Task-aligned | PAA |
|---|---|---|
| Head from COCO weights | stock | yours |
| Head from random weights | stock | yours |

The primary comparison, fixed before any scores were seen, is PAA against task-aligned with the head from COCO weights, paired by video. The random-start comparison is secondary.

In every cell the one-to-one branch is removed, so the one-to-many loss keeps a constant weight. Ultralytics' soft targets and its rule for a cell claimed by two labels (the label it overlaps more) stay as they are, so the only difference between columns is which cells are positive.

## 1. Candidates

For one label with box $g$ and centre $c_g$, the candidates are, **on each level separately**, the $k = 9$ cells nearest $c_g$ among the cells inside the box:

$$\mathcal{C}_g = \bigcup_{\ell} \operatorname{nearest}_k\big(\{ i : \text{level}(i) = \ell,\ i \in \text{in\_box}(g) \},\ c_g\big)$$

`in_box` is Ultralytics' own rule, including its widening of thin boxes, and the plumbing passes it in. With 3 levels a label has at most 27 candidates. A level with fewer than 9 in-box cells gives all of them.

Why nearest to the centre, not lowest cost: a large gown has more than 1,000 in-box cells at stride 8. Its 9 lowest-cost cells are all good, so the mixture would be forced to split good cells from good cells (TRAP_01 in the spec).

## 2. Score

For candidate $i$ of label $g$ with class $k_g$, predicted class logits $z_{i,c}$, $p_{i,c} = \sigma(z_{i,c})$, and predicted box $b_i$:

$$\ell_\text{cls} = \sum_{c=1}^{C} \Big[\, \mathbb{1}[c = k_g]\, \alpha (1-p_{i,c})^{\gamma} \big(-\log p_{i,c}\big) \;+\; \mathbb{1}[c \ne k_g]\, (1-\alpha)\, p_{i,c}^{\gamma} \big(-\log(1-p_{i,c})\big) \Big]$$

$$\ell_\text{box} = -\log \text{IoU}(b_i, g), \qquad \text{cost}_i = \ell_\text{cls} + \lambda\, \ell_\text{box}, \quad \lambda = 1,\ \alpha = 0.25,\ \gamma = 2$$

This is the reference's score: sigmoid focal loss over all classes, plus its `iou` box loss. `score` returns the two terms separately, and the plumbing adds them, so it can log the spread of each.

Compute $-\log p$ from the logit: $-\log \sigma(z) = \operatorname{softplus}(-z)$ and $-\log(1 - \sigma(z)) = \operatorname{softplus}(z)$. At the start, Ultralytics' `bias_init` puts stride-8 logits near $-10.05$, so $p \approx 4.3 \times 10^{-5}$. Clamping $p$ at $10^{-4}$ would make every stride-8 cell look the same (TRAP_02). The plumbing gives IoUs as (intersection + 1) / (union + 1) in pixels, like the reference, so the IoU is never 0.

## 3. The mixture

For one label, write its candidates' costs as $x_1, \dots, x_n$. Fit two Gaussians with EM, starting like the reference:

$$\mu^{(0)} = (\min x,\ \max x), \qquad \sigma^{2(0)} = (1, 1), \qquad \pi^{(0)} = (0.5, 0.5)$$

Each step, with $\mathcal{N}$ the normal density:

$$r_{ij} = \frac{\pi_j\, \mathcal{N}(x_i;\, \mu_j, \sigma^2_j)}{\sum_{j'} \pi_{j'}\, \mathcal{N}(x_i;\, \mu_{j'}, \sigma^2_{j'})}, \qquad n_j = \sum_i r_{ij} + 10\,\varepsilon$$

$$\mu_j = \frac{1}{n_j} \sum_i r_{ij}\, x_i, \qquad \sigma^2_j = \frac{1}{n_j} \sum_i r_{ij} (x_i - \mu_j)^2 + 10^{-6}, \qquad \pi_j = \frac{n_j}{\sum_{j'} n_{j'}}$$

where $\varepsilon$ is the machine epsilon of the dtype. Run exactly 10 steps. These are scikit-learn's formulas, and the tests compare your fit with `GaussianMixture(max_iter=10, tol=0, reg_covar=1e-6)`.

`fit_gmm` works on a batch: row $n$ of `x` holds one label's costs and `valid` says which entries are real. Padded entries can hold any finite number and must change nothing. About 400 labels arrive per training batch, so no Python loop over rows.

## 4. Positives

After the fit, label each candidate with its more likely component (ties go to component 0, the one started at the minimum). Component 0 is the foreground side. Among the foreground candidates, find the one with the highest mixture density

$$\log \big( \pi_0 \mathcal{N}(x_i; \mu_0, \sigma_0^2) + \pi_1 \mathcal{N}(x_i; \mu_1, \sigma_1^2) \big)$$

and call its cost $x^\ast$. The positives are all candidates with $x_i \le x^\ast$. That is the reference's rule (`compute_paa`, Fig. 3c in the paper), not "posterior above 0.5".

Two fallbacks: a row with fewer than 4 valid candidates, or with no foreground candidate, takes all its candidates.

## Your turn

Write the four functions in `ppe/paa.py`. Shapes are in `API.md`. Run

```bash
.venv/bin/python grade.py --stage 5 --only
```

Stage 5 needs PyTorch and scikit-learn, so use the project's `.venv`. All earlier stages also pass with it.

## Questions

1. Two gloves touch. A cell inside glove $g$ predicts a box that covers the other glove. Which term of the cost tells the mixture that this cell is wrong for $g$, and why can't the other term?
2. At the start, the stride-8 class cost is about 0.70 higher than at stride 32 for every cell: the spec's 2.77 gap in $-\log p$, times $\alpha = 0.25$ (TRAP_03). What could the mixture do with a label whose candidates come from all three levels?
3. A label has 27 candidates, all equally good. What does your rule return, and is that what PAA intends?

## After the tests pass

The pilot run logs, for each epoch: positives per label for small, medium and large boxes; the share of positives at each level; the fallback rate; and the spread of each cost term. Look at them before the main runs. See `README.md` for the commands, and ask before any run longer than one epoch.
