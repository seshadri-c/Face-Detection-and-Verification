import numpy as np
import torch
from face_dv.ver.data import subject_split, all_pairs, indices_of
from face_dv.ver.metrics import roc_points, auc, eer, choose_threshold, summarize
from face_dv.ver.models import EmbedNet
from face_dv.ver.train import loss_fn


def test_split_disjoint():
    for s in range(5):
        a, b, c = subject_split(s)
        assert len(a) == 28 and len(b) == 6 and len(c) == 6
        assert not (set(a) & set(b)) and not (set(a) & set(c)) and not (set(b) & set(c))


def test_pairs_count():
    lab = np.repeat(np.arange(6), 10)
    i, j, y = all_pairs(lab, np.arange(60))
    assert y.sum() == 6 * 45 and len(y) == 60 * 59 // 2


def test_metrics_perfect_and_random():
    y = np.r_[np.ones(100), np.zeros(100)].astype(int)
    f, t, _ = roc_points(np.r_[np.ones(100), np.zeros(100)] + 0.0, y)
    assert auc(f, t) > 0.999 and eer(f, t) < 1e-6
    rng = np.random.RandomState(0); s = rng.rand(4000); yy = (rng.rand(4000) < 0.5).astype(int)
    f, t, _ = roc_points(s, yy)
    assert abs(auc(f, t) - 0.5) < 0.05 and abs(eer(f, t) - 0.5) < 0.05


def test_threshold_from_val_only():
    y = np.r_[np.ones(50), np.zeros(50)].astype(int); s = np.r_[np.ones(50) * .8, np.ones(50) * .2]
    thr = choose_threshold(s, y)
    assert 0.2 < thr <= 0.8
    r = summarize(s, y, s, y)
    assert r["accuracy"] == 1.0


def test_losses_run():
    net = EmbedNet(16); x = torch.randint(0, 255, (8, 1, 112, 92), dtype=torch.uint8)
    lab = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    from face_dv.ver.models import PairHead
    for k in ("contrastive", "triplet", "bce"):
        l = loss_fn(k, net(x), lab, PairHead(16)); l.backward(); assert torch.isfinite(l)
