import numpy as np
import torch
from face_dv.det.model import FaceYolo, detect
from face_dv.det.loss import yolo_loss
from face_dv.det.anchors import kmeans_anchors, wh_iou, PAPER_ANCHORS
from face_dv.det.data import boxes_to_net, boxes_to_orig, letterbox_params


def test_shapes_and_loss_decreases():
    torch.manual_seed(0)
    m = FaceYolo(PAPER_ANCHORS)
    x = torch.randint(0, 255, (2, 3, 416, 416), dtype=torch.uint8)
    p = m(x)
    assert p.shape == (2, 3, 13, 13, 5)
    tg = [torch.tensor([[100., 100, 140, 150]]), torch.zeros(0, 4)]
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    l0 = None
    for _ in range(15):
        loss, _ = yolo_loss(m, m(x).float(), tg)
        opt.zero_grad(); loss.backward(); opt.step()
        l0 = l0 or float(loss)
    assert float(loss) < l0


def test_detect_returns_boxes():
    m = FaceYolo(PAPER_ANCHORS).eval()
    d = detect(m, torch.zeros(1, 3, 416, 416, dtype=torch.uint8), score_thr=0.0)
    assert d[0].shape[1] == 5


def test_letterbox_roundtrip():
    b = np.array([[10, 20, 30, 40.]]); w, h = 1024, 768
    n = boxes_to_net(np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], 1), w, h)
    o = boxes_to_orig(n, w, h)
    assert np.allclose(o, [[10, 20, 30, 40]], atol=1e-3)


def test_kmeans_improves_iou():
    rng = np.random.RandomState(0)
    wh = np.exp(rng.randn(2000, 2) * 0.5 + np.log([60, 80]))
    a, s = kmeans_anchors(wh, 3)
    assert s > wh_iou(wh, np.array(PAPER_ANCHORS, float)).max(1).mean()
