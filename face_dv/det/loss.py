"""YOLO-style loss for one class: box (xy BCE, wh log-MSE, small-box up-weighting) + objectness BCE
with an ignore region (IoU>0.5 to any GT) for negatives. Each GT is assigned to the anchor with best
shape-IoU at its centre cell; collisions (two faces, same cell+anchor) keep the last one."""
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou


def yolo_loss(model, p, targets, l_coord=5.0, l_noobj=0.5, ignore_iou=0.5):
    B, A, H, W, _ = p.shape
    dev = p.device
    p = p.float()
    boxes, obj = model.decode(p)
    anchors = model.anchors
    tobj = torch.zeros(B, A, H, W, device=dev)
    ign = torch.zeros(B, A, H, W, dtype=torch.bool, device=dev)
    lxy = lwh = torch.zeros((), device=dev)
    npos = 0
    xy_terms, wh_terms = [], []
    for b, t in enumerate(targets):
        if len(t) == 0:
            continue
        t = t.to(dev)
        iou = box_iou(boxes[b].detach().reshape(-1, 4), t)  # (A*H*W, n)
        ign[b] = (iou.max(1).values > ignore_iou).view(A, H, W)
        gw = t[:, 2] - t[:, 0]; gh = t[:, 3] - t[:, 1]
        gcx = (t[:, 0] + t[:, 2]) / 2; gcy = (t[:, 1] + t[:, 3]) / 2
        inter = torch.minimum(gw[:, None], anchors[None, :, 0]) * torch.minimum(gh[:, None], anchors[None, :, 1])
        aiou = inter / (gw[:, None] * gh[:, None] + (anchors[:, 0] * anchors[:, 1])[None] - inter)
        a = aiou.argmax(1)
        gi = (gcx / model.stride).long().clamp(0, W - 1); gj = (gcy / model.stride).long().clamp(0, H - 1)
        tobj[b, a, gj, gi] = 1.0
        ign[b, a, gj, gi] = False
        # last-wins dedup so each cell/anchor is regressed once
        key = (a * H + gj) * W + gi
        uniq = {int(k): n for n, k in enumerate(key.tolist())}
        sel = torch.tensor(sorted(uniq.values()), device=dev)
        a, gj, gi = a[sel], gj[sel], gi[sel]
        gw, gh, gcx, gcy = gw[sel], gh[sel], gcx[sel], gcy[sel]
        pp = p[b, a, gj, gi]
        wgt = 2.0 - (gw * gh) / (416.0 * 416.0)
        txy = torch.stack([gcx / model.stride - gi, gcy / model.stride - gj], 1).clamp(0, 1)
        xy_terms.append((F.binary_cross_entropy_with_logits(pp[:, :2], txy, reduction="none").sum(1) * wgt))
        twh = torch.stack([torch.log(gw / anchors[a, 0]), torch.log(gh / anchors[a, 1])], 1)
        wh_terms.append((((pp[:, 2:4] - twh) ** 2).sum(1) * 0.5 * wgt))
        npos += len(sel)
    if xy_terms:
        lxy = torch.cat(xy_terms).sum(); lwh = torch.cat(wh_terms).sum()
    bce = F.binary_cross_entropy_with_logits(obj, tobj, reduction="none")
    pos = tobj > 0
    lobj = bce[pos].sum() + l_noobj * bce[(~pos) & (~ign)].sum()
    total = (l_coord * (lxy + lwh) + lobj) / B
    return total, {"xy": float(lxy) / B, "wh": float(lwh) / B, "obj": float(lobj) / B, "npos": npos / B}
