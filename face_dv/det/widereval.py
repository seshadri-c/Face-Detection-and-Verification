"""Faithful numpy reimplementation of the official WIDER FACE validation protocol (Easy / Medium / Hard AP).

Follows the logic of the official MATLAB/`eval_tools` evaluation (as also ported to Python by the community):
  * ground truth + Easy/Medium/Hard "keep" index lists come from the official eval_tools .mat files;
  * scores are min-max normalised over the whole prediction set, predictions sorted by score;
  * each prediction is matched to its max-overlap GT (overlap uses the official +1 pixel convention);
    a match to a GT that is NOT in the setting's keep list is ignored (neither TP nor FP); a match to a keep GT
    counts as TP only the first time; everything else is a false positive;
  * the PR curve is sampled at 1000 score thresholds, AP = area under the precision envelope (VOC-style).
It was written from that description, not copied, and compared line by line against the official `evaluation.m`,
`norm_score.m` and `boxoverlap.m` shipped in the official eval_tools archive. The MATLAB tool itself was NOT run
(no MATLAB here), so exact numerical parity with it is unverified. Checks: tests/test_widereval.py and
scripts/sanity_eval.py (GT-as-predictions gives AP 0.9999; shifted boxes give ~0).
One deliberate difference: where a threshold admits zero proposals the official code divides 0/0; we use precision 0.
`iou_thresh=0.5` is the standard setting.
"""
import os
import numpy as np
from scipy.io import loadmat

THRESH_NUM = 1000


def load_gt(gt_dir):
    g = loadmat(os.path.join(gt_dir, "wider_face_val.mat"))
    sets = {s: loadmat(os.path.join(gt_dir, f"wider_{s}_val.mat"))["gt_list"] for s in ("easy", "medium", "hard")}
    events = [str(e[0][0]) for e in g["event_list"]]
    files = [[str(f[0][0]) for f in fl[0]] for fl in g["file_list"]]
    boxes = [[b[0].astype(np.float64) for b in bl[0]] for bl in g["face_bbx_list"]]
    keep = {s: [[np.asarray(k[0]).reshape(-1).astype(int) for k in kl[0]] for kl in sets[s]] for s in sets}
    return events, files, boxes, keep


def overlaps_plus1(a, b):
    """IoU matrix with the +1 pixel convention; a:(N,4) xyxy, b:(M,4) xyxy."""
    aw = a[:, 2] - a[:, 0] + 1; ah = a[:, 3] - a[:, 1] + 1
    bw = b[:, 2] - b[:, 0] + 1; bh = b[:, 3] - b[:, 1] + 1
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    return inter / (aw[:, None] * ah[:, None] + (bw * bh)[None] - inter)


def match_image(pred_xywh, gt_xywh, keep_idx, iou_thresh):
    """pred sorted by score desc. Returns (recall_after_each_pred, proposal_flag)."""
    p = pred_xywh[:, :4].copy(); g = gt_xywh.copy()
    p[:, 2:] += p[:, :2]; g[:, 2:] += g[:, :2]
    ov = overlaps_plus1(p, g)
    in_keep = np.zeros(len(g), bool)
    in_keep[keep_idx - 1] = True
    state = np.zeros(len(g))  # 0 unseen, 1 TP matched, -1 ignored
    proposal = np.ones(len(p))
    recall_after = np.zeros(len(p))
    ntp = 0
    best = ov.argmax(1); bestv = ov.max(1)
    for h in range(len(p)):
        if bestv[h] >= iou_thresh:
            m = best[h]
            if not in_keep[m]:
                state[m] = -1; proposal[h] = -1
            elif state[m] == 0:
                state[m] = 1; ntp += 1
        recall_after[h] = ntp
    return recall_after, proposal


def match_status(pred_xywh, gt_xywh, keep_idx, iou_thresh):
    """Per-prediction status (pred sorted by score desc): 1 = TP, 0 = FP, -1 = ignored (matched a face outside the subset)."""
    p = pred_xywh[:, :4].copy(); g = gt_xywh.copy()
    p[:, 2:] += p[:, :2]; g[:, 2:] += g[:, :2]
    ov = overlaps_plus1(p, g)
    in_keep = np.zeros(len(g), bool); in_keep[keep_idx - 1] = True
    taken = np.zeros(len(g), bool)
    best = ov.argmax(1); bestv = ov.max(1)
    st = np.zeros(len(p), np.int8)
    for h in range(len(p)):
        if bestv[h] >= iou_thresh:
            m = best[h]
            if not in_keep[m]:
                st[h] = -1
            elif not taken[m]:
                taken[m] = True; st[h] = 1
    return st


def evaluate_exact(preds, gt_dir, iou_thresh=0.5):
    """Same matching rules as `evaluate`, but AP from the exact global score ranking (no 1000-threshold grid).
    The official grid operates on min-max normalised scores; detectors whose scores saturate near 1 (e.g. sigmoid
    objectness) lose resolution at the top of the curve there, which understates AP. Reported *in addition to* the
    official-protocol number, never instead of it."""
    events, files, boxes, keep = load_gt(gt_dir)
    res = {}
    for s in ("easy", "medium", "hard"):
        sc, stt, count = [], [], 0
        for i, ev in enumerate(events):
            for j, fn in enumerate(files[i]):
                k = keep[s][i][j]; count += len(k); g = boxes[i][j]
                p = preds.get((ev, fn), np.zeros((0, 5)))
                if len(g) == 0 or len(p) == 0:
                    continue
                p = p[np.argsort(-p[:, 4], kind="stable")]
                st = match_status(p, g, k, iou_thresh)
                sc.append(p[:, 4]); stt.append(st)
        sc = np.concatenate(sc); stt = np.concatenate(stt)
        o = np.argsort(-sc, kind="stable"); stt = stt[o]; stt = stt[stt >= 0]
        tp = np.cumsum(stt == 1); fp = np.cumsum(stt == 0)
        res[s] = voc_ap(tp / count, tp / np.maximum(tp + fp, 1))
    return res


def image_pr(scores, proposal, recall_after):
    """Vector form of the 1000-threshold sampling. scores desc."""
    thr = 1 - (np.arange(THRESH_NUM) + 1) / THRESH_NUM
    n = np.searchsorted(-scores, -thr, side="right")  # number of preds with score >= thr
    out = np.zeros((THRESH_NUM, 2))
    ok = n > 0
    cum_prop = np.cumsum(proposal == 1)
    out[ok, 0] = cum_prop[n[ok] - 1]
    out[ok, 1] = recall_after[n[ok] - 1]
    return out


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def evaluate(preds, gt_dir, iou_thresh=0.5):
    """preds: dict[(event, filename_without_ext)] -> (N,5) array [x,y,w,h,score] in original pixels.
    Returns {'easy','medium','hard'} AP, plus the PR curves."""
    events, files, boxes, keep = load_gt(gt_dir)
    allsc = [p[:, 4] for p in preds.values() if len(p)]
    smin = min(s.min() for s in allsc); smax = max(s.max() for s in allsc)
    den = max(smax - smin, 1e-12)
    res, curves = {}, {}
    for s in ("easy", "medium", "hard"):
        pr = np.zeros((THRESH_NUM, 2)); count = 0
        for i, ev in enumerate(events):
            for j, fn in enumerate(files[i]):
                k = keep[s][i][j]
                count += len(k)
                g = boxes[i][j]
                p = preds.get((ev, fn), np.zeros((0, 5)))
                if len(g) == 0 or len(p) == 0:
                    continue
                p = p[np.argsort(-p[:, 4])].copy()
                p[:, 4] = (p[:, 4] - smin) / den
                ra, prop = match_image(p, g, k, iou_thresh)
                pr += image_pr(p[:, 4], prop, ra)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr[:, 0] > 0, pr[:, 1] / pr[:, 0], 0.0)
        rec = pr[:, 1] / count
        res[s] = voc_ap(rec, prec); curves[s] = (rec, prec)
    return res, curves
