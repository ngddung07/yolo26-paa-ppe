"""Wilcoxon signed-rank test. Supplied code, written by Claude."""
import numpy as np


def wilcoxon(differences):
    """Exact two-sided p-value. Zeros are dropped and ties get the average rank."""
    d = np.asarray(differences, float)
    d = d[d != 0]
    if not len(d):
        return 1.0
    size = np.abs(d)
    # Twice the average rank, so tied ranks stay whole numbers.
    ranks = np.array([(size < s).sum() * 2 + (size == s).sum() + 1 for s in size])
    ways = np.zeros(ranks.sum() + 1)
    ways[0] = 1
    for r in ranks:                      # each difference is equally likely to be + or -
        ways[r:] += ways[:-r].copy()
    w = ranks[d > 0].sum()
    return float(min(1.0, 2 * min(ways[:w + 1].sum(), ways[w:].sum()) / ways.sum()))
