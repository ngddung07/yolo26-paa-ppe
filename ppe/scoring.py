"""Stage 1: turn matched boxes into an average precision score."""
import numpy as np


def match(ious, thresholds):
    D, G = ious.shape
    T = len(thresholds)
    output = np.zeros((T, D), dtype=bool)
    for t, threshold in enumerate(thresholds):
        filled_labels = set()
        for d in range(D):
            for g in np.argsort(-ious[d], kind='stable'):
                if g not in filled_labels and ious[d, g] >= threshold:
                    output[t, d] = True
                    filled_labels.add(g)
                    break
    return output


def average_precision(hits, n_gt):
    T, N = hits.shape
    avg_precision = np.empty(T)
    for t in range(T):
        precision = np.empty(101)
        hits_cumsum = np.cumsum(hits[t])
        p_t = hits_cumsum / np.arange(1, N + 1)
        r_t = hits_cumsum / n_gt
        p_t_cummax = np.maximum.accumulate(p_t[::-1])[::-1]
        i = 0
        for r in range(101):
            while i < N and r_t[i] < r / 100:
                i += 1
            precision[r] = p_t_cummax[i] if i < N else 0
        avg_precision[t] = np.mean(precision)
    return avg_precision

