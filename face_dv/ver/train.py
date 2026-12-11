"""Train a Siamese/metric network on ORL with subject-disjoint splits.
losses: contrastive | triplet | bce  (bce = original-style |e1-e2| + sigmoid head, the 2020 formulation)."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from .data import load_orl, subject_split, all_pairs, indices_of
from .models import EmbedNet, PairHead
from .metrics import summarize, roc_points, eer

def require_cuda():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: refusing CPU fallback")
    torch.zeros(1).cuda()


def augment(x, g):
    """x uint8 (B,1,H,W) tensor on GPU -> float augmented in [0,255]. flip, small affine, brightness/contrast."""
    B = x.shape[0]
    x = x.float()
    ang = (torch.rand(B, device=x.device, generator=g) - 0.5) * 2 * (10 * np.pi / 180)
    sc = 1 + (torch.rand(B, device=x.device, generator=g) - 0.5) * 0.2
    tx = (torch.rand(B, device=x.device, generator=g) - 0.5) * 0.16
    ty = (torch.rand(B, device=x.device, generator=g) - 0.5) * 0.16
    flip = (torch.rand(B, device=x.device, generator=g) < 0.5).float() * 2 - 1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    c = 1 + (torch.rand(B, 1, 1, 1, device=x.device, generator=g) - 0.5) * 0.5
    b = (torch.rand(B, 1, 1, 1, device=x.device, generator=g) - 0.5) * 50
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m + b).clamp(0, 255)


def pk_batch(labels_np, subjects, P, K, rng):
    subs = rng.choice(subjects, P, replace=False)
    idx = []
    for s in subs:
        pool = np.where(labels_np == s)[0]
        idx.extend(rng.choice(pool, K, replace=False))
    return np.array(idx)


def loss_fn(kind, emb, lab, head, margin_c=1.0, margin_t=0.2):
    sim_same = lab[:, None] == lab[None, :]
    eye = torch.eye(len(lab), dtype=torch.bool, device=emb.device)
    if kind == "contrastive":  # on L2-normalised embeddings, Euclidean distance
        d = torch.cdist(emb, emb)
        pos = sim_same & ~eye; neg = ~sim_same
        return (d[pos] ** 2).mean() + (F.relu(margin_c - d[neg]) ** 2).mean()
    if kind == "triplet":  # batch-hard
        d = torch.cdist(emb, emb)
        dp = (d - 1e6 * (~sim_same | eye).float()).max(1).values
        dn = (d + 1e6 * sim_same.float()).min(1).values
        return F.relu(dp - dn + margin_t).mean()
    if kind == "bce":
        i, j = torch.triu_indices(len(lab), len(lab), 1, device=emb.device)
        y = sim_same[i, j].float()
        logit = head(emb[i], emb[j])
        w = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))  # balance
        return (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean()
    raise ValueError(kind)


@torch.no_grad()
def embed_all(net, imgs, dev, bs=200):
    net.eval(); out = []
    for s in range(0, len(imgs), bs):
        out.append(net(imgs[s:s + bs].to(dev)))
    return torch.cat(out)


def pair_scores(kind, emb, head, i, j):
    e1, e2 = emb[i], emb[j]
    if kind == "bce":
        with torch.no_grad():
            return head(e1, e2).cpu().numpy()
    return (e1 * e2).sum(1).cpu().numpy()  # cosine similarity of unit vectors


def run_split(kind, seed, imgs_t, labels, dev, steps=800, P=14, K=4, lr=2e-3, dim=128, eval_every=40,
              widths=(16, 32, 64, 96, 128), input_scale=1.0, dropout=0.0, wd=1e-4, margin_t=0.2, cfg_name=None):
    tr_s, va_s, te_s = subject_split(seed)
    tr_i, va_i, te_i = indices_of(labels, tr_s), indices_of(labels, va_s), indices_of(labels, te_s)
    vi, vj, vy = all_pairs(labels, va_i); ti, tj, ty = all_pairs(labels, te_i)
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    net = EmbedNet(dim, widths, sigmoid_out=(kind == "bce"), input_scale=input_scale, dropout=dropout).to(dev)
    head = PairHead(dim).to(dev)
    params = list(net.parameters()) + (list(head.parameters()) if kind == "bce" else [])
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    X = imgs_t.to(dev); L = torch.from_numpy(labels).to(dev)
    best = (9, None, -1)
    for step in range(1, steps + 1):
        net.train()
        b = pk_batch(labels, tr_s, P, K, rng)
        x = augment(X[b], g)
        emb = net(x)
        loss = loss_fn(kind, emb, L[b], head, margin_t=margin_t)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % eval_every == 0:
            net.eval(); head.eval()
            e = embed_all(net, X, dev)
            vs = pair_scores(kind, e, head, torch.from_numpy(vi).to(dev), torch.from_numpy(vj).to(dev))
            f, t, _ = roc_points(vs, vy); v_eer = eer(f, t)
            if v_eer < best[0]:
                best = (v_eer, {k: v.clone() for k, v in net.state_dict().items()},
                        {k: v.clone() for k, v in head.state_dict().items()}, step)
    net.load_state_dict(best[1]); head.load_state_dict(best[2]); net.eval(); head.eval()
    e = embed_all(net, X, dev)
    T = lambda a: torch.from_numpy(a).to(dev)
    vs = pair_scores(kind, e, head, T(vi), T(vj)); ts = pair_scores(kind, e, head, T(ti), T(tj))
    res = summarize(vs, vy, ts, ty)
    res.update({"seed": seed, "loss": kind, "config": cfg_name, "best_step": best[3], "train_subjects": tr_s.tolist(),
                "val_subjects": va_s.tolist(), "test_subjects": te_s.tolist()})
    return res, net, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orl", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--losses", default="contrastive,triplet,bce"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--config", default="default", help="name in face_dv.ver.tune.CONFIGS (or per-loss: contrastive=name,triplet=name)")
    ap.add_argument("--save_dir", default=None, help="save the seed-0 model of each loss (final checkpoints)")
    a = ap.parse_args()
    require_cuda(); dev = torch.device("cuda")
    imgs, labels = load_orl(a.orl)
    imgs_t = torch.from_numpy(imgs)[:, None]
    results = []
    for kind in a.losses.split(","):
        for seed in range(a.seeds):
            t = time.time()
            from .tune import CONFIGS
            cn = dict(x.split('=') for x in a.config.split(',')).get(kind, 'default') if '=' in a.config else a.config
            r, net, head = run_split(kind, seed, imgs_t, labels, dev, cfg_name=cn, **CONFIGS[cn])
            r["time_s"] = time.time() - t; results.append(r)
            print(kind, seed, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
            if a.save_dir and seed == 0:
                os.makedirs(a.save_dir, exist_ok=True)
                torch.save({"net": net.state_dict(), "head": head.state_dict(), "kind": kind, "dim": net.dim,
                            "train_subjects": r["train_subjects"], "threshold": r["threshold_from_val"],
                            "sigmoid_out": kind == "bce", "widths": list(net.widths), "input_scale": net.input_scale}, os.path.join(a.save_dir, f"siamese_{kind}_split0.pt"))
    json.dump(results, open(a.out, "w"))


if __name__ == "__main__":
    main()
