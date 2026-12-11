"""Detect faces in an image, then identify each against an enrolled gallery (or verify a pair).

  python demo.py identify --image test.jpg --gallery data/orl_gallery --det_ckpt checkpoints/det_kmeans.pt \
         --emb_ckpt checkpoints/siamese_contrastive_split0.pt --out out.jpg
  python demo.py verify --a face1.png --b face2.png --emb_ckpt ...

Gallery layout: <gallery>/<identity>/*.{png,jpg,pgm} of already-cropped faces (e.g. ORL). Use dataset images only.
Index backends: numpy (default) | faiss | mongo (pass --mongo_uri). Detector: ours | mtcnn.
"""
import argparse, glob, os
import numpy as np
from PIL import Image, ImageDraw
import torch


def load_rgb(p):
    return np.array(Image.open(p).convert("RGB"))


def detect_ours(img, ckpt, dev, thr=0.3):
    from face_dv.det.model import FaceYolo, detect
    from face_dv.det.data import letterbox_params, boxes_to_orig, PAD_VALUE
    import cv2
    ck = torch.load(ckpt, map_location="cpu")
    m = FaceYolo(ck["anchors"], act=ck.get("act", "leaky"), bn=ck.get("bn", True)).to(dev).eval(); m.load_state_dict(ck["model"])
    h, w = img.shape[:2]; s, px, py, nw, nh = letterbox_params(w, h)
    canvas = np.full((416, 416, 3), PAD_VALUE, np.uint8); canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    x = torch.from_numpy(canvas).permute(2, 0, 1)[None].to(dev)
    d = detect(m, x, score_thr=thr)[0].cpu().numpy()
    b = boxes_to_orig(d[:, :4], w, h) if len(d) else d[:, :4]
    return np.concatenate([b, d[:, 4:5]], 1)


def detect_mtcnn(img, dev, thr=0.9):
    from facenet_pytorch import MTCNN
    b, p = MTCNN(keep_all=True, device=dev).detect(Image.fromarray(img))
    if b is None:
        return np.zeros((0, 5))
    b, p = np.asarray(b, np.float64), np.asarray(p, np.float64)
    k = p > thr
    return np.concatenate([b[k], p[k, None]], 1)


def crop(img, b, margin=0.1):
    h, w = img.shape[:2]; bw, bh = b[2] - b[0], b[3] - b[1]
    x1, y1 = int(max(0, b[0] - margin * bw)), int(max(0, b[1] - margin * bh))
    x2, y2 = int(min(w, b[2] + margin * bw)), int(min(h, b[3] + margin * bh))
    return img[y1:y2, x1:x2]


def get_embedder(a, dev):
    from face_dv.embed import SiameseEmbedder, FacenetEmbedder
    return FacenetEmbedder(dev) if a.embedder == "facenet" else SiameseEmbedder(a.emb_ckpt, dev)


def build_gallery(a, emb):
    from face_dv.index import EmbeddingIndex
    paths = sorted(p for ext in ("png", "jpg", "jpeg", "pgm") for p in glob.glob(os.path.join(a.gallery, "*", f"*.{ext}")))
    faces = [load_rgb(p) for p in paths]
    E = np.concatenate([emb(faces[i:i + 64]) for i in range(0, len(faces), 64)])
    ix = EmbeddingIndex(E.shape[1], a.backend, a.mongo_uri)
    ix.add(E, [os.path.basename(os.path.dirname(p)) for p in paths])
    return ix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["identify", "verify"])
    ap.add_argument("--image"); ap.add_argument("--gallery"); ap.add_argument("--a"); ap.add_argument("--b")
    ap.add_argument("--detector", default="ours", choices=["ours", "mtcnn"]); ap.add_argument("--det_ckpt")
    ap.add_argument("--embedder", default="siamese", choices=["siamese", "facenet"]); ap.add_argument("--emb_ckpt")
    ap.add_argument("--threshold", type=float, default=None, help="cosine threshold; default = checkpoint's val-chosen one")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "faiss", "mongo"]); ap.add_argument("--mongo_uri")
    ap.add_argument("--det_thr", type=float, default=0.3); ap.add_argument("--out", default="demo_out.jpg")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = get_embedder(a, dev)
    if a.mode == "verify":
        e = emb([load_rgb(a.a), load_rgb(a.b)]); sim = float((e[0] * e[1]).sum() / np.linalg.norm(e[0]) / np.linalg.norm(e[1]))
        thr = a.threshold if a.threshold is not None else emb.threshold
        print(f"cosine={sim:.4f} threshold={thr} -> {'SAME' if thr is not None and sim >= thr else 'DIFFERENT/NO-THRESHOLD'}")
        return
    thr = a.threshold if a.threshold is not None else emb.threshold
    if thr is None:
        raise SystemExit("give --threshold (choose it on validation pairs, see docs/PROTOCOL.md)")
    img = load_rgb(a.image)
    dets = detect_ours(img, a.det_ckpt, dev, a.det_thr) if a.detector == "ours" else detect_mtcnn(img, dev)
    ix = build_gallery(a, emb)
    pil = Image.fromarray(img); dr = ImageDraw.Draw(pil)
    for d in dets:
        c = crop(img, d[:4])
        if c.size == 0:
            continue
        status, matches = ix.identify(emb([c])[0], thr)
        label = f"{matches[0][0]} {matches[0][1]:.2f}" if status == "known" else f"unknown ({matches[0][1]:.2f})" if matches else "unknown"
        dr.rectangle(list(map(float, d[:4])), outline=(0, 255, 0) if status == "known" else (255, 0, 0), width=2)
        dr.text((d[0] + 2, d[1] + 2), label, fill=(255, 255, 0))
        print(f"box={d[:4].round(1).tolist()} score={d[4]:.2f} -> {label}")
    pil.save(a.out)


if __name__ == "__main__":
    main()
