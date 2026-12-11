"""Sanity checks of the WIDER evaluator on the real val ground truth (no model involved):
 (1) predictions = all GT boxes with score 1  -> AP must be 1.0 for Easy/Medium/Hard
 (2) predictions = GT boxes shifted by 30% of their size (IoU < 0.5) -> AP must be ~0
 (3) predictions = GT boxes in keep list only, random scores -> AP 1.0 on that setting.
usage: python scripts/sanity_eval.py data/wider/eval_tools/ground_truth"""
import sys, json
import numpy as np
from face_dv.det.widereval import load_gt, evaluate

gt = sys.argv[1]
events, files, boxes, keep = load_gt(gt)
rng = np.random.RandomState(0)
p1, p2, p3 = {}, {}, {}
for i, ev in enumerate(events):
    for j, fn in enumerate(files[i]):
        b = boxes[i][j]
        if len(b) == 0:
            continue
        p1[(ev, fn)] = np.concatenate([b, np.ones((len(b), 1))], 1)
        s = b.copy(); s[:, 0] += 0.6 * s[:, 2]
        p2[(ev, fn)] = np.concatenate([s, np.ones((len(b), 1))], 1)
        p3[(ev, fn)] = np.concatenate([b, rng.rand(len(b), 1) * 0.5 + 0.5], 1)
out = {}
for name, p in (("gt_as_pred", p1), ("shifted_gt", p2), ("gt_random_scores", p3)):
    out[name] = evaluate(p, gt)[0]; print(name, out[name], flush=True)
json.dump(out, open("results/sanity_eval.json", "w"), indent=1)
