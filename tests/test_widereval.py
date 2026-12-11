import numpy as np
from face_dv.det.widereval import match_image, image_pr, voc_ap, overlaps_plus1, THRESH_NUM


def run(pred, gt, keep, thr=0.5):
    p = np.array(pred, float); g = np.array(gt, float)
    p = p[np.argsort(-p[:, 4])]
    ra, prop = match_image(p, g, np.array(keep), thr)
    return ra, prop, p


def test_perfect():
    ra, prop, p = run([[0, 0, 10, 10, .9], [50, 50, 20, 20, .8]], [[0, 0, 10, 10], [50, 50, 20, 20]], [1, 2])
    assert list(ra) == [1, 2] and list(prop) == [1, 1]


def test_duplicate_is_false_positive():
    ra, prop, _ = run([[0, 0, 10, 10, .9], [0, 0, 10, 10, .8]], [[0, 0, 10, 10]], [1])
    assert list(ra) == [1, 1]
    assert list(prop) == [1, 1]  # the duplicate stays a proposal -> counted as FP in precision


def test_ignored_gt_not_penalised():
    # gt 2 is not in the keep list: detection on it is ignored (proposal=-1)
    ra, prop, _ = run([[0, 0, 10, 10, .9], [50, 50, 5, 5, .8]], [[0, 0, 10, 10], [50, 50, 5, 5]], [1])
    assert list(prop) == [1, -1]


def test_ap_perfect_curve():
    sc = np.array([0.9, 0.8]); ra = np.array([1, 2]); prop = np.ones(2)
    pr = image_pr(sc, prop, ra)
    prec = np.where(pr[:, 0] > 0, pr[:, 1] / np.maximum(pr[:, 0], 1), 0); rec = pr[:, 1] / 2
    assert abs(voc_ap(rec, prec) - 1.0) < 1e-9


def test_overlap_plus1():
    a = np.array([[0, 0, 9, 9.]]); assert abs(overlaps_plus1(a, a)[0, 0] - 1) < 1e-9


def test_exact_status():
    from face_dv.det.widereval import match_status
    p = np.array([[0, 0, 10, 10, .9], [0, 0, 10, 10, .8], [50, 50, 5, 5, .7], [200, 200, 4, 4, .6]], float)
    g = np.array([[0, 0, 10, 10], [50, 50, 5, 5]], float)
    assert list(match_status(p, g, np.array([1]), 0.5)) == [1, 0, -1, 0]
