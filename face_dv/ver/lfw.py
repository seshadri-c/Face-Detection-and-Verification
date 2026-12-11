"""LFW pairs (official pairs.txt, 10 folds x (300 same + 300 different)). Zero-shot evaluation of:
 facenet VGGFace2 | our ORL-trained siamese checkpoints | raw pixels.
Per fold the threshold is chosen on the other 9 folds (never on the test fold). Images: lfw-funneled,
centre crop of 150x150 (of 250x250) resized to the model input; no face detector / alignment beyond funneling."""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .metrics import roc_points, auc, eer, choose_threshold, at_threshold


def parse_pairs(path):
    L = open(path).read().strip().split("\n"); n, m = map(int, L[0].split()); L = L[1:]; pairs = []
    for f in range(n):
        for k in range(m):
            a = L[f * 2 * m + k].split(); pairs.append((f, a[0], int(a[1]), a[0], int(a[2]), 1))
        for k in range(m):
            a = L[f * 2 * m + m + k].split(); pairs.append((f, a[0], int(a[1]), a[2], int(a[3]), 0))
    return pairs


def img_path(root, name, i):
    return os.path.join(root, name, f"{name}_{i:04d}.jpg")


def load(root, pairs, crop=150):
    keys = sorted({(n, i) for _, a, i, b, j, _ in pairs for n, i in ((a, i), (b, j))})
    arr = {}
    for n, i in keys:
        im = np.array(Image.open(img_path(root, n, i)).convert("RGB"))
        o = (im.shape[0] - crop) // 2
        arr[(n, i)] = im[o:o + crop, o:o + crop]
    return keys, arr


def embed(kind, keys, arr, dev, ckpt=None):
    X = torch.from_numpy(np.stack([arr[k] for k in keys])).float().permute(0, 3, 1, 2)
    out = []
    if kind == "raw_pixels":
        g = X.mean(1, keepdim=True); g = F.interpolate(g, size=(56, 46), mode="area").flatten(1)
        return F.normalize(g - g.mean(1, keepdim=True), dim=1).numpy()
    if kind == "facenet":
        from facenet_pytorch import InceptionResnetV1
        m = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
        with torch.no_grad():
            for s in range(0, len(X), 100):
                x = F.interpolate(X[s:s + 100], size=(160, 160), mode="bilinear", align_corners=False).to(dev)
                out.append(F.normalize(m((x - 127.5) / 128.0), dim=1).cpu())
        return torch.cat(out).numpy()
    from .models import EmbedNet
    ck = torch.load(ckpt, map_location="cpu"); net = EmbedNet(ck["dim"], tuple(ck.get("widths", (16, 32, 64, 96, 128))), sigmoid_out=ck.get("sigmoid_out", False), input_scale=ck.get("input_scale", 1.0)).eval().to(dev)
    net.load_state_dict(ck["net"])
    G = (0.299 * X[:, 0] + 0.587 * X[:, 1] + 0.114 * X[:, 2])[:, None]
    with torch.no_grad():
        for s in range(0, len(G), 200):
            out.append(net(F.interpolate(G[s:s + 200], size=(112, 92), mode="area").to(dev)).cpu())
    E = torch.cat(out)
    return (F.normalize(E, dim=1) if ck.get("sigmoid_out") else E).numpy()


def evaluate(E, keys, pairs):
    idx = {k: n for n, k in enumerate(keys)}
    fold = np.array([p[0] for p in pairs]); y = np.array([p[5] for p in pairs])
    s = np.array([float(E[idx[(a, i)]] @ E[idx[(b, j)]]) for _, a, i, b, j, _ in pairs])
    accs, aucs, eers = [], [], []
    for f in range(fold.max() + 1):
        thr = choose_threshold(s[fold != f], y[fold != f])
        accs.append(at_threshold(s[fold == f], y[fold == f], thr)["accuracy"])
        far, tar, _ = roc_points(s[fold == f], y[fold == f]); aucs.append(auc(far, tar)); eers.append(eer(far, tar))
    f = lambda v: [float(np.mean(v)), float(np.std(v))]
    return {"accuracy_mean_std": f(accs), "auc_mean_std": f(aucs), "eer_mean_std": f(eers)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="lfw_funneled dir"); ap.add_argument("--pairs", required=True)
    ap.add_argument("--siamese", nargs="*", default=[]); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = parse_pairs(a.pairs); keys, arr = load(a.root, pairs)
    res = {"n_pairs": len(pairs), "protocol": "10-fold, threshold from other 9 folds, zero-shot, no alignment beyond funneling"}
    res["raw_pixels"] = evaluate(embed("raw_pixels", keys, arr, dev), keys, pairs)
    res["facenet_vggface2"] = evaluate(embed("facenet", keys, arr, dev), keys, pairs)
    for c in a.siamese:
        res["orl_" + os.path.basename(c)[:-3]] = evaluate(embed("siamese", keys, arr, dev, c), keys, pairs)
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
