"""Builds letterboxed 416x416 caches for WIDER FACE train and val and the k-means anchors file."""
import argparse, json, os
import numpy as np
from .data import parse_wider_gt, build_cache, boxes_to_net
from .anchors import kmeans_anchors
from .evaluate import val_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wider", default="data/wider"); ap.add_argument("--out", default="data/cache")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = parse_wider_gt(os.path.join(a.wider, "wider_face_split", "wider_face_train_bbx_gt.txt"))
    if not os.path.exists(os.path.join(a.out, "train.json")):
        build_cache([(n, b) for n, b in tr], os.path.join(a.wider, "WIDER_train", "images"), os.path.join(a.out, "train"))
    items = val_items(os.path.join(a.wider, "eval_tools", "ground_truth"))
    if not os.path.exists(os.path.join(a.out, "val.json")):
        build_cache([(rel, None) for _, _, rel in items], os.path.join(a.wider, "WIDER_val", "images"), os.path.join(a.out, "val"))
    # anchors: k-means(1-IoU) on train boxes in 416-letterboxed pixels (valid boxes >= 2px)
    from .data import usable_train_boxes
    meta = json.load(open(os.path.join(a.out, "train.json")))
    wh = np.concatenate([usable_train_boxes(np.array(m["boxes"], np.float32).reshape(-1, 10), m["w"], m["h"])[:, 2:] -
                         usable_train_boxes(np.array(m["boxes"], np.float32).reshape(-1, 10), m["w"], m["h"])[:, :2]
                         for m in meta])
    stats = {"n_boxes": int(len(wh)), "w_pctl_5_25_50_75_95": np.percentile(wh[:, 0], [5, 25, 50, 75, 95]).tolist(),
             "h_pctl_5_25_50_75_95": np.percentile(wh[:, 1], [5, 25, 50, 75, 95]).tolist()}
    from .anchors import PAPER_ANCHORS, wh_iou
    stats["mean_best_iou_paper_anchors"] = float(wh_iou(wh, np.array(PAPER_ANCHORS, float)).max(1).mean())
    anchors, score = kmeans_anchors(wh, 3)
    stats["mean_best_iou_kmeans3"] = score
    json.dump({"anchors": anchors, "stats": stats}, open(os.path.join(a.out, "anchors_kmeans.json"), "w"), indent=1)
    print(json.dumps({"anchors": anchors, "stats": stats}, indent=1))


if __name__ == "__main__":
    main()
