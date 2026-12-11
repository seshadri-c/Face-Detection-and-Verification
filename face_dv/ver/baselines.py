"""Baselines on the same subject-disjoint ORL splits: raw pixels, PCA (eigenfaces, fit on train subjects only),
pretrained FaceNet (facenet-pytorch InceptionResnetV1, VGGFace2 weights, zero-shot, no ORL training)."""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from .data import load_orl, subject_split, all_pairs, indices_of
from .metrics import summarize


def cos_scores(E, i, j):
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return (E[i] * E[j]).sum(1)


def pixels(imgs):
    x = torch.from_numpy(imgs).float()[:, None]
    x = F.interpolate(x, size=(56, 46), mode="area")
    return x.flatten(1).numpy()


def pretrained_embeddings(imgs, dev, weights="vggface2"):
    from facenet_pytorch import InceptionResnetV1
    m = InceptionResnetV1(pretrained=weights).eval().to(dev)
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 100):
            x = torch.from_numpy(imgs[s:s + 100]).float()[:, None].to(dev)
            x = F.interpolate(x, size=(160, 160), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            x = (x - 127.5) / 128.0  # facenet fixed standardisation
            out.append(m(x).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orl", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs, labels = load_orl(a.orl)
    px = pixels(imgs)
    fn = pretrained_embeddings(imgs, dev)
    res = []
    for seed in range(a.seeds):
        tr_s, va_s, te_s = subject_split(seed)
        tr_i = indices_of(labels, tr_s)
        vi, vj, vy = all_pairs(labels, indices_of(labels, va_s)); ti, tj, ty = all_pairs(labels, indices_of(labels, te_s))
        # raw pixels (mean-centred with train mean), cosine
        mu = px[tr_i].mean(0)
        feats = {"raw_pixels": px - mu}
        # PCA: eigenfaces from train subjects only
        from sklearn.decomposition import PCA
        for nc in (30, 100):
            pca = PCA(n_components=nc, random_state=0).fit(px[tr_i])
            feats[f"pca{nc}"] = pca.transform(px)
        feats["facenet_vggface2_zeroshot"] = fn
        for name, E in feats.items():
            r = summarize(cos_scores(E, vi, vj), vy, cos_scores(E, ti, tj), ty)
            r.update({"seed": seed, "method": name}); res.append(r)
            print(name, seed, round(r["eer"], 4), round(r["auc"], 4), flush=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
