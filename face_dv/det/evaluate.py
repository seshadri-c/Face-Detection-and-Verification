"""Evaluate a detector on WIDER FACE val with the Easy/Medium/Hard protocol and measure speed.
  python -m face_dv.det.evaluate --method ours --ckpt X.pt --val_cache data/cache/val --out results/det_X.json
  python -m face_dv.det.evaluate --method mtcnn|mtcnn_relaxed|haar --wider data/wider --out ...
"""
import argparse, json, os, time
import numpy as np
import torch
from .data import boxes_to_orig, letterbox_params
from .widereval import load_gt, evaluate, evaluate_exact


def val_items(gt_dir):
    events, files, _, _ = load_gt(gt_dir)
    return [(ev, fn, f"{ev}/{fn}.jpg") for ev, fl in zip(events, files) for fn in fl]


def preds_ours(ckpt, cache, items, dev, bs=32, fp16=True, score_thr=0.005, nms_iou=0.45):
    from .model import FaceYolo, detect
    ck = torch.load(ckpt, map_location="cpu")
    m = FaceYolo(ck["anchors"], act=ck.get("act", "leaky"), bn=ck.get("bn", True)); m.load_state_dict(ck["model"])
    m.to(dev).eval()
    imgs = np.load(cache + ".npy", mmap_mode="r"); meta = json.load(open(cache + ".json"))
    assert len(meta) == len(items) and all(mm["name"] == it[2] for mm, it in zip(meta, items))
    preds = {}
    for s in range(0, len(items), bs):
        x = torch.from_numpy(np.array(imgs[s:s + bs])).permute(0, 3, 1, 2).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            dets = detect(m, x, score_thr=score_thr, nms_iou=nms_iou)
        for k, d in enumerate(dets):
            ev, fn, _ = items[s + k]; mm = meta[s + k]
            d = d.float().cpu().numpy()
            if len(d):
                b = boxes_to_orig(d[:, :4], mm["w"], mm["h"])
                d = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2], d[:, 4:5]], 1)
            preds[(ev, fn)] = d.reshape(-1, 5)
    return preds, m


def speed_ours(m, dev, n=200):
    from .model import detect
    x1 = torch.randint(0, 255, (1, 3, 416, 416), dtype=torch.uint8, device=dev)
    out = {"gpu": torch.cuda.get_device_name(0), "params_M": sum(p.numel() for p in m.parameters()) / 1e6}
    for tag, fp16 in (("fp32", False), ("fp16", True)):
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16): detect(m, x1)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n):
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16): detect(m, x1)
        torch.cuda.synchronize(); out[f"gpu_{tag}_bs1_ms"] = (time.time() - t) / n * 1000
    xb = torch.randint(0, 255, (32, 3, 416, 416), dtype=torch.uint8, device=dev)
    with torch.autocast("cuda", dtype=torch.float16): detect(m, xb)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        with torch.autocast("cuda", dtype=torch.float16): detect(m, xb)
    torch.cuda.synchronize(); out["gpu_fp16_bs32_img_per_s"] = 320 / (time.time() - t)
    mc = FaceYoloCPU(m); torch.set_num_threads(4)
    xc = x1.cpu(); mc(xc)
    t = time.time()
    for _ in range(20): mc(xc)
    out["cpu_4threads_bs1_ms"] = (time.time() - t) / 20 * 1000
    return out


def FaceYoloCPU(m):
    import copy
    from .model import detect
    c = copy.deepcopy(m).cpu().eval()
    return lambda x: detect(c, x)


def preds_baseline(method, wider, items, dev):
    import cv2
    preds, times = {}, []
    if method.startswith("mtcnn"):
        from facenet_pytorch import MTCNN
        thr = [0.6, 0.7, 0.7] if method == "mtcnn" else [0.3, 0.4, 0.4]
        det = MTCNN(keep_all=True, device=dev, thresholds=thr, min_face_size=20)
    else:
        casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for k, (ev, fn, rel) in enumerate(items):
        im = cv2.cvtColor(cv2.imread(os.path.join(wider, "WIDER_val", "images", rel)), cv2.COLOR_BGR2RGB)
        t = time.time()
        if method.startswith("mtcnn"):
            from PIL import Image
            b, p = det.detect(Image.fromarray(im))
            d = np.zeros((0, 5)) if b is None else np.concatenate([b[:, :2], b[:, 2:] - b[:, :2], p[:, None]], 1)
        else:
            g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            r, _, w = casc.detectMultiScale3(g, 1.1, 3, outputRejectLevels=True)
            d = np.zeros((0, 5)) if len(r) == 0 else np.concatenate([r.astype(float), np.asarray(w, float).reshape(-1, 1)], 1)
        times.append(time.time() - t)
        preds[(ev, fn)] = d.reshape(-1, 5)
        if k % 500 == 0: print(method, k, len(items), flush=True)
    return preds, {"mean_ms_per_image_incl_pre_post": 1000 * float(np.mean(times)), "note": "original-resolution images, variable size"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="ours")
    ap.add_argument("--ckpt"); ap.add_argument("--val_cache"); ap.add_argument("--wider", default="data/wider")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nms", type=float, default=0.45)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    dev = torch.device("cuda")
    gt = os.path.join(a.wider, "eval_tools", "ground_truth")
    items = val_items(gt)
    res = {"method": a.method, "ckpt": os.path.basename(a.ckpt) if a.ckpt else None, "iou": 0.5, "n_images": len(items)}
    if a.method == "ours":
        preds, m = preds_ours(a.ckpt, a.val_cache, items, dev, nms_iou=a.nms)
        res["speed"] = speed_ours(m, dev); res["anchors"] = [list(x) for x in m.anchors.cpu().tolist()]
        res["epoch"] = torch.load(a.ckpt, map_location="cpu").get("epoch")
    else:
        preds, sp = preds_baseline(a.method, a.wider, items, dev); res["speed"] = sp
    t = time.time(); ap_, curves = evaluate(preds, gt, 0.5)
    res["AP50"] = ap_; res["AP50_exact_ranking"] = evaluate_exact(preds, gt, 0.5); res["eval_s"] = time.time() - t
    res["n_detections"] = int(sum(len(v) for v in preds.values()))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    np.savez(a.out.replace(".json", "_pr.npz"), **{f"{k}_rec": v[0] for k, v in curves.items()},
             **{f"{k}_prec": v[1] for k, v in curves.items()})


if __name__ == "__main__":
    main()
