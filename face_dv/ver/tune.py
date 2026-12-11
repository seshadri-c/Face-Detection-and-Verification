"""Small hyper-parameter sweep for the from-scratch metric networks. Selection uses mean *validation* EER only
(seeds 0-4); test pairs are not looked at. Disclosed caveat: with only 40 subjects, validation subjects of one
split are test subjects of another split, so the chosen config carries a slight (4-config) selection leak into the
10-split test numbers; the a-priori default config is reported alongside."""
import argparse, json, time
import numpy as np
import torch
from .data import load_orl
from .train import run_split, require_cuda

CONFIGS = {
    "default": dict(),
    "small_net": dict(widths=(8, 16, 32, 64, 96)),
    "long": dict(steps=2000),
    "half_res": dict(input_scale=0.5, steps=1200),
    "drop_wd": dict(dropout=0.3, wd=1e-3, steps=1200),
    "low_lr_long": dict(lr=5e-4, steps=2000),
    "small_half_long": dict(widths=(8, 16, 32, 64, 96), input_scale=0.5, steps=2000),
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orl", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--losses", default="contrastive,triplet")
    a = ap.parse_args(); require_cuda(); dev = torch.device("cuda")
    imgs, labels = load_orl(a.orl); imgs_t = torch.from_numpy(imgs)[:, None]
    out = []
    for name, cfg in CONFIGS.items():
        for kind in a.losses.split(","):
            v = []
            for seed in range(a.seeds):
                r, _, _ = run_split(kind, seed, imgs_t, labels, dev, cfg_name=name, **cfg); v.append(r["val_eer"])
            out.append({"config": name, "loss": kind, "mean_val_eer": float(np.mean(v)), "std_val_eer": float(np.std(v))})
            print(out[-1], flush=True)
    json.dump({"configs": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in c.items()} for k, c in CONFIGS.items()},
               "results": out}, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
