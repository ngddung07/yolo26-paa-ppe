"""Head-only training for the assignment study (stage 5). Supplied code, written by Claude.

Four cells: assignment "tal" (Ultralytics' task-aligned, top 10) or "paa" (ppe/paa.py), and a head that starts
from COCO weights or from random weights. In every cell:
- layers 0 to 22 are frozen (freeze=23), so only the head trains, and their BatchNorm layers stay in eval mode;
- the one-to-one branch is removed, so the one-to-many loss has a constant weight (no 0.8 -> 0.1 decay);
- soft targets and the rule for a cell claimed by two labels are Ultralytics' own: only the positive mask differs.
Each run writes head_checks.json (the spec's startup checks) and assign_diag.jsonl (one line per epoch).
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.utils.torch_utils import unwrap_model

from plumbing.labels import NAMES

HEAD = 23                    # Detect is the last of yolo26n's 24 layers
K, LAMBDA, ALPHA, GAMMA = 9, 1.0, 0.25, 2.0
EM_STEPS, MIN_CANDIDATES = 10, 4
SIZES = (32 ** 2, 96 ** 2)   # COCO's small / medium / large, in training-image pixels


def levels_of(strides):
    """(A,) stride of each cell -> (A,) level 0, 1, 2, smallest stride first."""
    return torch.searchsorted(strides.unique(), strides)


class Diagnostics:
    """Sums kept on the GPU during an epoch; read once at its end."""

    def __init__(self):
        self.sums, self.first = {}, None

    def add(self, **values):
        for k, v in values.items():
            v = v.detach().double()
            self.sums[k] = self.sums[k] + v if k in self.sums else v.clone()

    def record(self, in_box, mask_pos, gt_bboxes, mask_gt, strides):
        """Positives per label by box size, and the share of positives on each level."""
        valid = mask_gt.squeeze(-1).bool()
        wh = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp(min=0)
        size = torch.bucketize(wh.prod(-1), torch.tensor(SIZES, device=wh.device, dtype=wh.dtype))
        npos = mask_pos.bool().sum(-1).double()
        lv = levels_of(strides)
        per_level = torch.stack([(mask_pos.bool() & (lv == i)).sum() for i in range(3)]).double()
        self.add(gts=torch.stack([(valid & (size == i)).sum() for i in range(3)]),
                 pos=torch.stack([(npos * (valid & (size == i))).sum() for i in range(3)]),
                 level=per_level, no_candidate=(valid & ~in_box.any(-1)).sum())

    def epoch(self):
        s = {k: v.tolist() for k, v in self.sums.items()}
        self.sums = {}
        out = {}
        if "gts" in s:
            out.update({f"pos_per_gt_{n}": round(p / g, 3) if g else None
                        for n, g, p in zip(("small", "medium", "large"), s["gts"], s["pos"])})
            out["gts"] = dict(zip(("small", "medium", "large"), map(int, s["gts"])))
            total = sum(s["level"]) or 1
            out.update({f"pos_share_p{i + 3}": round(x / total, 3) for i, x in enumerate(s["level"])})
            out["no_candidate_rate"] = round(s["no_candidate"] / (sum(s["gts"]) or 1), 4)
        if "rows" in s:
            out["em_fallback_rate"] = round(s["fallback"] / (s["rows"] or 1), 4)
            out["std_cls_term"] = round(s["std_cls"] / (s["std_rows"] or 1), 4)
            out["std_box_term"] = round(s["std_box"] / (s["std_rows"] or 1), 4)
        return out


class StockAssigner(TaskAlignedAssigner):
    """Ultralytics' assignment, unchanged, with the same logging as PAA."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.diag = Diagnostics()

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, **extra):
        extra.pop("logits", None)
        mask_pos, align_metric, overlaps = super().get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_bboxes,
                                                                anc_points, mask_gt, **extra)
        in_box = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt.bool()) & mask_gt.bool()
        self.diag.record(in_box, mask_pos, gt_bboxes, mask_gt, self.anc_strides)
        return mask_pos, align_metric, overlaps


class PAAAssigner(StockAssigner):
    """Ultralytics' assigner with the positive mask from ppe/paa.py."""

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, logits=None, **extra):
        from ppe import paa
        mask_gt = mask_gt.bool()
        in_box = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt) & mask_gt      # (B, G, A)
        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, in_box, **extra)
        B, G, A = in_box.shape
        levels = levels_of(self.anc_strides)
        cand = paa.candidates(anc_points, levels, gt_bboxes.reshape(-1, 4), in_box.reshape(-1, A), K)
        cand = cand.reshape(B, G, A) & in_box

        # Pack each label's candidates into a row of at most K per level.
        width = min(K * (int(levels.max()) + 1), A)
        flag, idx = cand.reshape(-1, A).to(torch.uint8).topk(width, dim=1)
        valid = flag.bool()
        image = torch.arange(B, device=idx.device).repeat_interleave(G)[:, None]
        boxes, gt = pd_bboxes[image, idx].float(), gt_bboxes.reshape(-1, 1, 4).float()
        lt, rb = torch.maximum(boxes[..., :2], gt[..., :2]), torch.minimum(boxes[..., 2:], gt[..., 2:])
        inter = (rb - lt).clamp(min=0).prod(-1)
        area = lambda b: (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
        ious = (inter + 1) / (area(boxes) + area(gt) - inter + 1)                     # as the reference does
        cls_cost, box_cost = paa.score(logits[image, idx].float(), gt_labels.reshape(-1).long(), ious, ALPHA, GAMMA)
        cost = torch.where(valid, cls_cost + LAMBDA * box_cost, torch.zeros_like(cls_cost))
        pos = paa.positives(cost, valid, EM_STEPS, MIN_CANDIDATES) & valid
        mask_pos = torch.zeros(B * G, A, dtype=torch.bool, device=idx.device).scatter_(1, idx, pos)
        mask_pos = (mask_pos.reshape(B, G, A) & in_box).to(torch.int8)

        n = valid.sum(1)
        rows = n > 0
        spread = n >= 2
        std = lambda t: (torch.where(valid, t, 0).pow(2).sum(1) / n.clamp(min=1)
                         - (torch.where(valid, t, 0).sum(1) / n.clamp(min=1)) ** 2).clamp(min=0).sqrt()
        self.diag.add(rows=rows.sum(), fallback=(rows & (n < MIN_CANDIDATES)).sum(), std_rows=spread.sum(),
                      std_cls=(std(cls_cost) * spread).sum(), std_box=(std(LAMBDA * box_cost) * spread).sum())
        self.diag.record(in_box, mask_pos, gt_bboxes, mask_gt, self.anc_strides)
        return mask_pos, align_metric, overlaps


class HeadLoss(v8DetectionLoss):
    """The one-to-many loss alone, with the chosen assigner; PAA also gets the class logits."""

    def __init__(self, model, assigner_class):
        self.assigner_class = assigner_class
        super().__init__(model, tal_topk=10)

    def loss(self, preds, batch):
        extra = {}
        if isinstance(self.assigner, PAAAssigner):
            extra["logits"] = preds["scores"].permute(0, 2, 1).detach().float()
        loss, items = self.get_assigned_targets_and_loss(preds, batch, **extra)[1:]
        return loss * preds["boxes"].shape[0], items


def prior_bias(stride, nc=len(NAMES)):
    """The class bias Detect.bias_init gives each level."""
    return math.log(5 / nc / (640 / stride) ** 2)


class HeadTrainer(DetectionTrainer):
    """Set `assignment` ("tal" or "paa") and `head_init` ("coco" or "random") with `make_trainer`."""

    assignment, head_init = "tal", "coco"

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        head = model.model[HEAD]
        head.one2one_cv2 = head.one2one_cv3 = None           # end2end is now False and bias_init skips it
        if self.head_init == "random":
            for m in head.modules():
                if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)):
                    m.reset_parameters()
                if isinstance(m, nn.BatchNorm2d):
                    m.reset_running_stats()
            head.bias_init()
        if weights is None:
            raise ValueError("the head study starts from yolo26n.pt: its backbone and neck are frozen")
        self.source_names = dict(getattr(weights, "names", {}) or {})
        self.coco_head = {k: v.detach().clone().cpu() for k, v in weights.model[HEAD].state_dict().items()}
        return model

    def _setup_train(self):
        super()._setup_train()
        model = unwrap_model(self.model)
        model.criterion = HeadLoss(model, PAAAssigner if self.assignment == "paa" else StockAssigner)
        self.diag_path = Path(self.save_dir) / "assign_diag.jsonl"
        self.checks = startup_checks(model, self.coco_head, self.head_init, self.source_names)
        self.add_callback("on_train_batch_end", HeadTrainer._check_batchnorm)
        self.add_callback("on_train_epoch_start", HeadTrainer._start_clock)
        self.add_callback("on_train_epoch_end", HeadTrainer._write_diagnostics)

    @staticmethod
    def _check_batchnorm(trainer):
        if trainer.checks.get("batchnorm_checked"):
            return
        model = unwrap_model(trainer.model)
        frozen = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) and int(n.split(".")[1]) < HEAD]
        training = [n for n in frozen if model.get_submodule(n).training]
        head_train = all(m.training for m in model.model[HEAD].modules() if isinstance(m, nn.BatchNorm2d))
        trainer.checks.update(batchnorm_checked=True, frozen_batchnorm=len(frozen),
                              frozen_batchnorm_in_train_mode=training, head_batchnorm_in_train_mode=head_train)
        write_checks(trainer)
        if training or not head_train:
            raise RuntimeError(f"BatchNorm modes are wrong: {training[:5]}, head training {head_train}")

    @staticmethod
    def _start_clock(trainer):
        trainer.epoch_clock = time.time()

    @staticmethod
    def _write_diagnostics(trainer):
        diag = unwrap_model(trainer.model).criterion.assigner.diag.epoch()
        line = {"epoch": trainer.epoch + 1, "seconds": round(time.time() - trainer.epoch_clock, 1), **diag}
        with open(trainer.diag_path, "a") as f:
            f.write(json.dumps(line) + "\n")


def startup_checks(model, coco_head, head_init, source_names):
    """The spec's TEST_05 and TEST_06, on the model as training starts. Raises if one fails."""
    head = model.model[HEAD]
    body = [n for n, p in model.named_parameters() if int(n.split(".")[1]) < HEAD and p.requires_grad]
    head_frozen = [n for n, p in head.named_parameters() if not p.requires_grad]
    last = [head.cv3[i][-1] for i in range(len(head.cv3))]
    biases = [(float(c.bias.mean()), float(c.bias.std()), prior_bias(float(s))) for c, s in zip(last, head.stride)]
    same, differ = [], []
    for k, v in head.state_dict().items():
        if k.endswith("num_batches_tracked"):
            continue
        c = coco_head.get(k)
        (same if c is not None and c.shape == v.shape and torch.equal(c, v.cpu()) else differ).append(k)
    new = {f"cv3.{i}.{len(head.cv3[i]) - 1}.{w}" for i in range(len(head.cv3)) for w in ("weight", "bias")}
    checks = {
        "assignment_cell": head_init,
        "one2one_removed": getattr(head, "one2one_cv2", None) is None,
        "trainable_outside_head": body,
        "frozen_inside_head": head_frozen,
        "class_names_shared_with_coco": sorted({n.lower() for n in NAMES} & {n.lower() for n in source_names.values()}),
        "last_class_conv": [list(c.weight.shape) for c in last],
        "class_bias_mean_std_expected": biases,
        "head_tensors_equal_to_coco": len(same),
        "head_tensors_not_equal_to_coco": differ,
    }
    ok = (checks["one2one_removed"] and not body and not head_frozen and not checks["class_names_shared_with_coco"]
          and all(abs(m - e) < 1e-4 and sd < 1e-6 for m, sd, e in biases)
          and all(s[0] == len(NAMES) for s in checks["last_class_conv"]))
    # COCO head: everything but each level's last class conv is COCO's. Random head: nothing is.
    ok = ok and (set(differ) == new if head_init == "coco" else not same)
    checks["passed"] = bool(ok)
    if not ok:
        raise RuntimeError(f"startup checks failed: {json.dumps(checks, indent=1)}")
    return checks


def write_checks(trainer):
    (Path(trainer.save_dir) / "head_checks.json").write_text(json.dumps(trainer.checks, indent=1))


def make_trainer(assignment, head_init):
    assert assignment in ("tal", "paa") and head_init in ("coco", "random")
    return type(f"HeadTrainer_{assignment}_{head_init}", (HeadTrainer,),
                {"assignment": assignment, "head_init": head_init})
