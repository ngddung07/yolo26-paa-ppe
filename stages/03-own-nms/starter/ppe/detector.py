"""Stage 3: turn raw YOLO output into detections with your own NMS."""
import numpy as np

from dung_nms import nms


def decode(raw, conf):
    raise NotImplementedError("decode")


def classwise_nms(boxes, scores, classes, iou_threshold):
    raise NotImplementedError("classwise_nms")
