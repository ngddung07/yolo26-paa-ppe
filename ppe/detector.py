"""Stage 3: turn raw YOLO output into detections with your own NMS."""
import numpy as np

from dung_nms import nms


def decode(raw, conf):
    mask = raw[4:] > conf
    confident = np.argwhere(mask)
    cls, proposal = confident[:, 0], confident[:, 1]
    conf_scores = raw[4:][cls, proposal]
    c_x, c_y, w, h = raw[:, proposal][0], raw[:, proposal][1], raw[:, proposal][2], raw[:, proposal][3]
    x0, y0, x1, y1 = c_x - w/2, c_y - h/2, c_x + w/2, c_y + h/2
    return np.array([x0, y0, x1, y1]).T, conf_scores, cls

def classwise_nms(boxes, scores, classes, iou_threshold):
    diff_classes = {}
    for i, cls in enumerate(classes):
        if cls not in diff_classes:
            diff_classes[cls] = [i]
        else:
            diff_classes[cls].append(i)
    K = []
    for cls, i_c in diff_classes.items():
        i_c = np.array(i_c)
        keep = nms(boxes[i_c], scores[i_c], iou_threshold)
        K += list(i_c[keep])
    return np.array(sorted(K, key=lambda i: (-scores[i], i)), dtype=int)
