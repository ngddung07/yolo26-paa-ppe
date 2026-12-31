"""Stage 5: probabilistic anchor assignment (PAA) for YOLO26's one-to-many branch.

Everything here is PyTorch and batched: one row per labelled box. See stages/05-paa-assignment/docs/en.md.
"""
import math

import torch
import torch.nn.functional as F


def candidates(centres, levels, gt_boxes, in_box, k=9):
    """centres (A, 2) cell centres in pixels; levels (A,) 0, 1 or 2; gt_boxes (N, 4) x1 y1 x2 y2;
    in_box (N, A) bool. Return (N, A) bool: per level, the k in-box cells nearest each box's centre."""
    N, A = in_box.shape
    box_centers_x, box_centers_y = (gt_boxes[:, 0] + gt_boxes[:, 2])/2, (gt_boxes[:, 1] + gt_boxes[:, 3])/2
    center_dists = (box_centers_x[:, None] - centres[:, 0][None, :])**2 + (box_centers_y[:, None] - centres[:, 1][None, :])**2
    center_dists = torch.where(in_box, center_dists, float('inf'))
    output = torch.zeros_like(in_box, dtype=bool)
    rows = torch.arange(N, device=in_box.device)[:, None]                 
    for level in range(3):
        cols = (levels == level).nonzero().squeeze(1)                       
        values, indices = torch.topk(center_dists[:, cols], min(k, len(cols)), dim=1, largest=False)
        output[rows, cols[indices]] = values < float('inf')                 
    return output

    
def score(logits, gt_classes, ious, alpha=0.25, gamma=2.0):
    """logits (N, K, C); gt_classes (N,); ious (N, K) in (0, 1].
        Return two (N, K) tensors: the focal class cost summed over all C classes, and the box cost -log IoU."""
    N = len(gt_classes)
    rows = torch.arange(N)
    prob = torch.where(logits >= 0, 1/(1 + torch.exp(-logits)), torch.exp(logits)/(torch.exp(logits) + 1))
    p_t = 1 - prob
    alpha_t = (1 - alpha) * torch.ones_like(logits)
    focal_loss_per_class = alpha_t * ((1 - p_t) ** gamma) * F.softplus(logits)
    p_t[rows, :, gt_classes] = prob[rows, :, gt_classes]
    alpha_t[rows, :, gt_classes] = alpha
    focal_loss_per_class[rows, :, gt_classes] = alpha_t[rows, :, gt_classes] * ((1 - p_t[rows, :, gt_classes]) ** gamma) * F.softplus(-logits[rows, :, gt_classes])
    focal_loss = torch.sum(focal_loss_per_class, dim=-1)
    box_cost = -torch.log(ious)
    return focal_loss, box_cost



def fit_gmm(x, valid, steps=10, reg=1e-6):
    """x (N, K) costs; valid (N, K) bool. Return means, variances, weights, each (N, 2)."""
    n = len(x)
    min_costs, max_costs = torch.amin(torch.where(valid, x, float('inf')), dim=1, keepdim=True), torch.amax(torch.where(valid, x, float('-inf')), dim=1, keepdim=True)
    means = torch.cat((min_costs, max_costs), dim=1).unsqueeze(1)
    weights = torch.full((n, 1, 2), 0.5, dtype=x.dtype, device=x.device)
    vars = torch.full((n, 1, 2), 1, dtype=x.dtype, device=x.device)
    eps = torch.finfo(x.dtype).eps
    n_valid = torch.sum(valid, dim=1, keepdim=True).unsqueeze(-1)
    x = torch.where(valid, x, 0).unsqueeze(-1)
    valid = valid.unsqueeze(-1)
    for step in range(steps):
        # E-step
        log_density = torch.log(weights) - 1/2 * torch.log(2 * torch.pi * vars) - 1/2 * (x - means)**2/vars
        log_density = log_density - torch.logsumexp(log_density, dim=-1, keepdim=True)
        r = torch.where(valid, torch.exp(log_density), 0)
        N = torch.sum(r, dim=1, keepdim=True) + 10 * eps
        means = torch.sum(x * r, dim=1, keepdim=True) / N
        vars = torch.sum(r * (x - means)**2, dim=1, keepdim=True) / N + reg
        weights = N / n_valid
    return means.squeeze(1), vars.squeeze(1), weights.squeeze(1)


def positives(x, valid, steps=10, min_candidates=4, reg=1e-6):
    """x (N, K) costs; valid (N, K) bool. Return (N, K) bool, the positive cells."""
    means, vars, weights = fit_gmm(x, valid, steps, reg)
    means, vars, weights = means.unsqueeze(1), vars.unsqueeze(1), weights.unsqueeze(1)
    valid_x = torch.where(valid, x, 0).unsqueeze(-1)

    log_density = torch.log(weights) - 1/2 * torch.log(2 * torch.pi * vars) - 1/2 * (valid_x - means)**2/vars

    foreground = (log_density[..., 0] >= log_density[..., 1]) & valid
    mixture_log_density = torch.logsumexp(log_density, dim=-1)
    mixture_log_density = torch.where(foreground, mixture_log_density, float('-inf'))
    indices = torch.argmax(mixture_log_density, dim=-1)
    cost = x.gather(1, indices[:, None])
    positive = valid & (x <= cost)
    all_valid_mask = (torch.sum(valid, dim=1) < min_candidates) | (torch.sum(foreground, dim=1) == 0)
    positives = torch.where(all_valid_mask.unsqueeze(1), valid, positive)
    return positives

