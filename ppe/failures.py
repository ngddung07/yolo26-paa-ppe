"""Stage 4: name each error, and make harder copies of the test images."""
import numpy as np

def sort_errors(ious, det_classes, gt_classes):
    D, G = len(det_classes), len(gt_classes)
    kinds = [4 for _ in range(D)]
    kind_name = ["correct", "duplicate", "wrong class", "wrong location", "background"]
    wrong_labels = [-1 for _ in range(D)]
    filled_labels = set()
    for d in range(D):
        for g in np.argsort(-ious[d], kind='stable'):
            if ious[d, g] >= 0.5:
                if det_classes[d] != gt_classes[g]:
                    if kinds[d] == 4:
                        kinds[d] = 2
                        wrong_labels[d] = g
                elif g not in filled_labels:
                    kinds[d] = 0
                    filled_labels.add(g)
                    wrong_labels[d] = -1
                    break
                else:
                    kinds[d] = 1
                    wrong_labels[d] = -1
            elif ious[d, g] >= 0.1 and det_classes[d] == gt_classes[g]:
                if kinds[d] == 4:
                    kinds[d] = 3
                    wrong_labels[d] = g
                break

    missed = [g not in filled_labels | set(wrong_labels) for g in range(G)]          
    return [kind_name[k] for k in kinds], missed



def low_contrast(image, factor):
    x = image.astype(float)
    x_bar = x.mean()
    return np.round(x_bar + factor * (x - x_bar)).astype(np.uint8)
