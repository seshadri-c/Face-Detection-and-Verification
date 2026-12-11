import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import TrainSet, collate
from .model import FaceYolo, detect
from .loss import yolo_loss
from .anchors import PAPER_ANCHORS


def require_cuda():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: refusing to fall back to CPU")
    torch.zeros(1).cuda()


def holdout_ap(model, ds, dev, bs=32):
    """AP@0.5 (VOC all-point, all valid faces >= 4px) on held-out *train* images; used only for epoch selection."""
    from torchvision.ops import box_iou
    model.eval(); scores, tps, npos = [], [], 0
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, collate_fn=collate)
    for imgs, gts in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            dets = detect(model, imgs.to(dev), nms_iou=0.45)
        for d, g in zip(dets, gts):
            g = g[((g[:, 2] - g[:, 0]) >= 4) & ((g[:, 3] - g[:, 1]) >= 4)]
            npos += len(g)
            d = d.float().cpu()
            used = torch.zeros(len(g), dtype=torch.bool)
            order = d[:, 4].argsort(descending=True)
            iou = box_iou(d[:, :4], g) if len(g) and len(d) else None
            for o in order.tolist():
                scores.append(float(d[o, 4])); tp = 0
                if iou is not None:
                    v, m = iou[o].max(0)
                    if v >= 0.5 and not used[m]:
                        used[m] = True; tp = 1
                tps.append(tp)
    if not scores:
        return 0.0
    idx = np.argsort(-np.array(scores)); tp = np.array(tps)[idx]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / max(npos, 1); prec = ctp / np.maximum(ctp + cfp, 1)
    from .widereval import voc_ap
    return voc_ap(rec, prec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="prefix of train cache (.npy/.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", default="paper", help="'paper' or path to anchors json")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--act", default="leaky"); ap.add_argument("--no_bn", action="store_true")
    a = ap.parse_args()
    require_cuda()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    anchors = PAPER_ANCHORS if a.anchors == "paper" else [tuple(x) for x in json.load(open(a.anchors))["anchors"]]
    dev = torch.device("cuda")
    print("gpu", torch.cuda.get_device_name(0), "anchors", anchors, flush=True)
    full = TrainSet(a.cache, augment=False)
    n = len(full)
    perm = np.random.RandomState(1234).permutation(n)  # fixed hold-out split, same for every variant
    hold, tr = perm[:a.holdout], perm[a.holdout:]
    train = TrainSet(a.cache, indices=tr, augment=True)
    hold_ds = TrainSet(a.cache, indices=hold, augment=False)
    dl = DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=True, worker_init_fn=lambda w: np.random.seed(a.seed * 100 + w + int(time.time()) % 1000))
    model = FaceYolo(anchors, act=a.act, bn=not a.no_bn).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    log, best = [], -1
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); agg = {}
        for it, (imgs, tg) in enumerate(dl):
            imgs = imgs.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(imgs)
            loss, parts = yolo_loss(model, p.float(), tg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            parts["loss"] = float(loss)
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v
        agg = {k: v / len(dl) for k, v in agg.items()}
        hap = holdout_ap(model, hold_ds, dev) if (ep % 5 == 4 or ep == a.epochs - 1) else None
        rec = {"epoch": ep + 1, "time_s": time.time() - t0, "holdout_ap50": hap, **agg}
        log.append(rec); print(json.dumps(rec), flush=True)
        ck = {"model": model.state_dict(), "anchors": anchors, "act": a.act, "bn": not a.no_bn, "epoch": ep + 1}
        torch.save(ck, os.path.join(a.out, "last.pt"))
        if hap is not None and hap > best:
            best = hap; torch.save(ck, os.path.join(a.out, "best_holdout.pt"))
        json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"))
    print("DONE best_holdout_ap50", best, flush=True)


if __name__ == "__main__":
    main()
