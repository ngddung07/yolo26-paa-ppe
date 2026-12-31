"""Run a trained model and save its detections. Written by Claude. NOT RUN YET: Ultralytics is not installed.

python3 runs/predict.py outputs/train/fold1_a_seed0/weights/last.pt --fold 1 --nms torchvision --out outputs/f1a.npz
python3 runs/predict.py ... --nms own --out outputs/f1a_own.npz        also checks every image against torchvision
python3 runs/predict.py ... --degrade low-contrast --out outputs/f1a_low.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cli import frozen                                                       # noqa: E402
from plumbing.labels import FOLDS, save_detections                           # noqa: E402

CONF, IOU, MAX_DET = 0.001, 0.7, 300          # the usual settings for computing mAP


def torchvision_nms(boxes, scores, classes, iou):
    import torch
    from torchvision.ops import nms
    keep = [np.nonzero(classes == c)[0] for c in np.unique(classes)]
    keep = [i[nms(torch.tensor(boxes[i]), torch.tensor(scores[i]), iou).numpy()] for i in keep]
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
    return keep[np.argsort(-scores[keep], kind="stable")]


def degrade(image, how):
    if how == "grey":
        return np.repeat(np.rint(image @ [0.299, 0.587, 0.114])[..., None], 3, axis=2).astype(np.uint8)
    if how == "low-contrast":
        from ppe.failures import low_contrast
        return low_contrast(image, 0.4)
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--fold", type=int, choices=FOLDS)
    where.add_argument("--frames", type=Path, help="JSON list of frame names")
    p.add_argument("--nms", choices=["torchvision", "own"], default="torchvision")
    p.add_argument("--degrade", choices=["none", "grey", "low-contrast"], default="none")
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.weights.name != "last.pt":
        sys.exit("score last.pt only; best.pt was chosen with a validation list")
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils import ops
    from ppe.detector import classwise_nms, decode
    raw = []

    class KeepRaw(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            out = preds[0] if isinstance(preds, (list, tuple)) else preds
            raw.extend((r.float().cpu().numpy(), img.shape[2:]) for r in out)
            return super().postprocess(preds, img, orig_imgs, **kwargs)

    frames = frozen(a.fold)["test"] if a.fold else json.loads(a.frames.read_text())
    model, dets, differ, spent = YOLO(a.weights), {}, [], 0.0
    for i in range(0, len(frames), a.batch):
        images = []
        for f in frames[i:i + a.batch]:
            with Image.open(ROOT / "outputs" / "data" / "images" / f"{Path(f).stem}.jpg") as im:
                images.append(degrade(np.asarray(im.convert("RGB")), a.degrade)[..., ::-1].copy())      # to BGR
        raw.clear()
        model.predict(images, predictor=KeepRaw, imgsz=a.imgsz, conf=0.25, verbose=False)
        if len(raw) != len(images):
            sys.exit(f"expected {len(images)} raw outputs, got {len(raw)}")
        for f, image, (r, shape) in zip(frames[i:i + a.batch], images, raw):
            if r.shape[0] != 4 + 18:
                sys.exit(f"raw output has shape {r.shape}, expected (22, anchors): is the NMS-free head on?")
            boxes, scores, classes = decode(r, CONF)
            keep = torchvision_nms(boxes, scores, classes, IOU)
            if a.nms == "own":
                start = time.time()
                mine = classwise_nms(boxes, scores, classes, IOU)
                spent += time.time() - start
                if not np.array_equal(mine, keep):
                    differ.append(f)
                keep = mine
            keep = keep[:MAX_DET]
            pixels = ops.scale_boxes(shape, torch.tensor(boxes[keep]), image.shape).numpy() * 1920 / image.shape[1]
            dets[f] = {"boxes": pixels, "scores": scores[keep], "classes": classes[keep]}
    save_detections(a.out, dets)
    print(f"saved {len(dets)} images to {a.out}")
    if a.nms == "own":
        print(f"own NMS differed from torchvision on {len(differ)} images {differ[:3]}, "
              f"and took {1000 * spent / len(frames):.1f} ms per image")


if __name__ == "__main__":
    main()
