"""Anchors: the three from the 2020 report and a k-means(1-IoU) fit on WIDER FACE train boxes."""
import numpy as np

PAPER_ANCHORS = [(10, 13), (16, 30), (33, 23)]  # (w, h) in pixels of the 416x416 input


def wh_iou(wh, anchors):
    inter = np.minimum(wh[:, None, 0], anchors[None, :, 0]) * np.minimum(wh[:, None, 1], anchors[None, :, 1])
    union = wh[:, 0:1] * wh[:, 1:2] + (anchors[:, 0] * anchors[:, 1])[None] - inter
    return inter / union


def kmeans_anchors(wh, k=3, iters=300, seed=0, restarts=10):
    """YOLOv2-style k-means with distance 1-IoU on (w,h). Returns anchors sorted by area and the mean best-IoU."""
    wh = np.asarray(wh, np.float64)
    best, best_score = None, -1
    for r in range(restarts):
        rng = np.random.RandomState(seed + r)
        cent = wh[rng.choice(len(wh), k, replace=False)]
        for _ in range(iters):
            assign = wh_iou(wh, cent).argmax(1)
            new = np.array([np.median(wh[assign == j], axis=0) if (assign == j).any() else cent[j] for j in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        score = wh_iou(wh, cent).max(1).mean()
        if score > best_score:
            best, best_score = cent, score
    best = best[np.argsort(best[:, 0] * best[:, 1])]
    return [tuple(float(round(v, 1)) for v in a) for a in best], float(best_score)
