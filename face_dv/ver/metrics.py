import numpy as np


def roc_points(scores, same):
    """FAR/TAR over all thresholds (higher score = more likely same)."""
    o = np.argsort(-scores, kind="mergesort")
    s, y = scores[o], same[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    # only keep the last index of each distinct score
    distinct = np.r_[s[1:] != s[:-1], True]
    tar = np.r_[0, tp[distinct] / max(y.sum(), 1)]; far = np.r_[0, fp[distinct] / max((1 - y).sum(), 1)]
    thr = np.r_[np.inf, s[distinct]]
    return far, tar, thr


def auc(far, tar):
    return float(np.trapz(tar, far))


def eer(far, tar):
    frr = 1 - tar
    i = np.argmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2)


def choose_threshold(scores, same):
    """Threshold maximising balanced accuracy on VALIDATION pairs (ties -> lowest threshold)."""
    far, tar, thr = roc_points(scores, same)
    bal = (tar + (1 - far)) / 2
    k = int(np.argmax(bal[1:])) + 1
    return float(thr[k])


def at_threshold(scores, same, thr):
    pred = scores >= thr
    tpr = float(pred[same == 1].mean()); tnr = float((~pred[same == 0]).mean())
    return {"accuracy": float((pred == (same == 1)).mean()), "balanced_accuracy": (tpr + tnr) / 2, "tpr": tpr, "tnr": tnr}


def tar_at_far(far, tar, f):
    ok = far <= f
    return float(tar[ok].max()) if ok.any() else 0.0


def summarize(val_scores, val_same, test_scores, test_same):
    thr = choose_threshold(val_scores, val_same)
    far, tar, _ = roc_points(test_scores, test_same)
    out = {"auc": auc(far, tar), "eer": eer(far, tar), "tar@far=1e-2": tar_at_far(far, tar, 1e-2),
           "tar@far=1e-1": tar_at_far(far, tar, 1e-1), "threshold_from_val": thr,
           "n_test_pairs": int(len(test_same)), "n_test_genuine": int(test_same.sum())}
    out.update(at_threshold(test_scores, test_same, thr))
    vfar, vtar, _ = roc_points(val_scores, val_same)
    out["val_eer"] = eer(vfar, vtar)
    return out
