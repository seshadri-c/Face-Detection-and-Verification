"""YOLO-style single-scale face detector: 416x416 -> 13x13 grid, 3 anchors, 5 outputs per anchor
(tx, ty, tw, th, objectness; one class so no class logit). Backbone follows the 2020 report:
5x5 convolutions + 2x2 max-pooling, linear final conv. Deviation: BatchNorm + LeakyReLU by default
(`act='tanh', bn=False` reproduces the original activation; see docs/PROTOCOL.md)."""
import torch
import torch.nn as nn


def block(cin, cout, k, act, bn):
    layers = [nn.Conv2d(cin, cout, k, padding=k // 2, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.Tanh() if act == "tanh" else nn.LeakyReLU(0.1, inplace=True))
    return nn.Sequential(*layers)


class FaceYolo(nn.Module):
    def __init__(self, anchors, widths=(16, 32, 64, 128, 256), head=512, act="leaky", bn=True):
        super().__init__()
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32))
        na = len(anchors)
        layers, c = [], 3
        for w in widths:  # 5 stages -> stride 32 -> 13x13
            layers += [block(c, w, 5, act, bn), nn.MaxPool2d(2, 2)]
            c = w
        layers += [block(c, head, 5, act, bn), block(head, head, 3, act, bn)]
        self.features = nn.Sequential(*layers)
        self.pred = nn.Conv2d(head, na * 5, 1)  # linear
        self.na = na
        self.stride = 32
        with torch.no_grad():  # objectness prior ~ 1%
            b = self.pred.bias.view(na, 5)
            b[:, 4] = -4.6

    def forward(self, x):
        x = x.float() / 255.0 - 0.5 if x.dtype == torch.uint8 else x
        p = self.pred(self.features(x))
        B, _, H, W = p.shape
        return p.view(B, self.na, 5, H, W).permute(0, 1, 3, 4, 2).contiguous()  # B,A,H,W,5

    def decode(self, p):
        """-> boxes xyxy in input pixels (B,A,H,W,4) and objectness logits (B,A,H,W)."""
        B, A, H, W, _ = p.shape
        gy, gx = torch.meshgrid(torch.arange(H, device=p.device), torch.arange(W, device=p.device), indexing="ij")
        cx = (torch.sigmoid(p[..., 0]) + gx) * self.stride
        cy = (torch.sigmoid(p[..., 1]) + gy) * self.stride
        aw = self.anchors[:, 0].view(1, A, 1, 1); ah = self.anchors[:, 1].view(1, A, 1, 1)
        w = aw * torch.exp(p[..., 2].clamp(max=5)); h = ah * torch.exp(p[..., 3].clamp(max=5))
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1), p[..., 4]


@torch.no_grad()
def detect(model, imgs, score_thr=0.005, nms_iou=0.45, max_det=300):
    """imgs uint8/float (B,3,416,416) -> list of (N,5) tensors [x1,y1,x2,y2,score] in input pixels."""
    from torchvision.ops import nms
    boxes, obj = model.decode(model(imgs))
    out = []
    for b in range(boxes.shape[0]):
        bx = boxes[b].reshape(-1, 4); sc = torch.sigmoid(obj[b].reshape(-1))
        k = sc > score_thr
        bx, sc = bx[k], sc[k]
        if len(sc) > 3000:
            top = sc.topk(3000).indices; bx, sc = bx[top], sc[top]
        keep = nms(bx, sc, nms_iou)[:max_det]
        out.append(torch.cat([bx[keep], sc[keep, None]], 1))
    return out
