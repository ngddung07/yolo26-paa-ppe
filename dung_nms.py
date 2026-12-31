import numpy as np


def box_iou(boxes_a, boxes_b):
    a_width, a_height = boxes_a[:, 2] - boxes_a[:, 0], boxes_a[:, 3] - boxes_a[:, 1]
    b_width, b_height = boxes_b[:, 2] - boxes_b[:, 0], boxes_b[:, 3] - boxes_b[:, 1]
    i_width = np.minimum(np.subtract.outer(boxes_a[:, 2], boxes_b[:, 0]), -np.subtract.outer(boxes_a[:, 0], boxes_b[:, 2]))
    i_width = np.maximum(0, np.minimum(np.minimum(i_width, a_width[:, None]), b_width[None, :]))
    i_height = np.minimum(np.subtract.outer(boxes_a[:, 3], boxes_b[:, 1]), -np.subtract.outer(boxes_a[:, 1], boxes_b[:, 3]))
    i_height = np.maximum(0, np.minimum(np.minimum(i_height, a_height[:, None]), b_height[None, :]))
    i_area = i_width * i_height
    a_area = a_width * a_height
    b_area = b_width * b_height
    iou = i_area / (np.add.outer(a_area, b_area) - i_area)
    return np.where(np.isnan(iou), 0, iou)

def sigmoid(x):
  return 1 / (1 + np.exp(-x))
  
def decode_grid(pred, stride, anchors):
    num_row, num_col, num_anchor, num_att = pred.shape # num_att = 4
    output = np.zeros((num_row, num_col, num_anchor, num_att))
    tx, ty, tw, th = pred[:, :, :, 0], pred[:, :, :, 1], pred[:, :, :, 2], pred[:, :, :, 3]
    col, row = np.arange(num_col), np.arange(num_row)
    a_tx, b_tx = anchors[:, 0], anchors[:, 1]
    centre_x = (sigmoid(tx) + col[None, :, None]) * stride
    centre_y = (sigmoid(ty) + row[:, None, None]) * stride
    width = a_tx[None, None, :] * np.exp(tw)
    height = b_tx[None, None, :] * np.exp(th)
    return np.stack((centre_x - width/2, centre_y - height/2, centre_x + width/2, centre_y + height/2), axis=-1)
    
def nms(boxes, scores, iou_threshold=0.45):
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size > 0:
        top = order[0]
        keep.append(top)
        rest = order[1:]
        ious = box_iou(boxes[[top]], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)