"""WIDER FACE parsing, letterbox cache building and the training dataset.

All boxes inside the cache / network are in 416x416 letterboxed pixel coordinates (xyxy).
Original-resolution boxes are kept in the meta file so evaluation is done in original image space.
"""
import json
import os
import numpy as np

SIZE = 416
PAD_VALUE = 114


def parse_wider_gt(txt_path):
    """Parses wider_face_{train,val}_bbx_gt.txt -> list of (relpath, boxes[N,10]).
    Columns: x y w h blur expression illumination invalid occlusion pose."""
    out = []
    with open(txt_path) as f:
        lines = [l.rstrip("\r\n") for l in f]
    i = 0
    while i < len(lines):
        name = lines[i]; i += 1
        n = int(lines[i]); i += 1
        rows = []
        for _ in range(max(n, 1)):  # an image with 0 faces still has one all-zero row
            rows.append([float(v) for v in lines[i].split()]); i += 1
        boxes = np.array(rows, dtype=np.float32).reshape(-1, 10)
        if n == 0:
            boxes = boxes[:0]
        out.append((name, boxes))
    return out


def letterbox_params(w, h, size=SIZE):
    s = size / max(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    return s, px, py, nw, nh


def boxes_to_net(boxes_xywh, w, h, size=SIZE):
    s, px, py, _, _ = letterbox_params(w, h, size)
    b = boxes_xywh[:, :4].copy()
    b[:, 2] += b[:, 0]; b[:, 3] += b[:, 1]
    b[:, [0, 2]] = b[:, [0, 2]] * s + px
    b[:, [1, 3]] = b[:, [1, 3]] * s + py
    return b


def boxes_to_orig(boxes_xyxy, w, h, size=SIZE):
    s, px, py, _, _ = letterbox_params(w, h, size)
    b = boxes_xyxy.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / s
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / s
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b


def build_cache(items, img_root, out_prefix, size=SIZE):
    """items: list of (relpath, boxes_or_None). Writes <prefix>.npy (N,size,size,3 uint8) and <prefix>.json."""
    import cv2
    n = len(items)
    arr = np.lib.format.open_memmap(out_prefix + ".npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    meta = []
    for k, (rel, boxes) in enumerate(items):
        im = cv2.imread(os.path.join(img_root, rel))
        if im is None:
            raise IOError(rel)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        s, px, py, nw, nh = letterbox_params(w, h, size)
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
        canvas[py:py + nh, px:px + nw] = im
        arr[k] = canvas
        m = {"name": rel, "w": w, "h": h}
        if boxes is not None:
            m["boxes"] = boxes.tolist()
        meta.append(m)
        if k % 1000 == 0:
            print("cache", out_prefix, k, "/", n, flush=True)
    arr.flush()
    json.dump(meta, open(out_prefix + ".json", "w"))


def usable_train_boxes(boxes, w, h, min_side=2.0):
    """Training boxes in net coords: drop `invalid` boxes and boxes smaller than min_side px at 416 scale."""
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32)
    keep = boxes[:, 7] == 0
    b = boxes_to_net(boxes[keep], w, h)
    wh = b[:, 2:] - b[:, :2]
    b = b[(wh[:, 0] >= min_side) & (wh[:, 1] >= min_side)]
    return b.astype(np.float32)


class TrainSet:
    """Cached letterboxed images + augmentation (flip, colour jitter, random zoom/translate)."""

    def __init__(self, prefix, indices=None, augment=True, seed=0):
        self.imgs = np.load(prefix + ".npy", mmap_mode="r")
        self.meta = json.load(open(prefix + ".json"))
        self.idx = list(range(len(self.meta))) if indices is None else list(indices)
        self.augment = augment
        self.boxes = [usable_train_boxes(np.array(m["boxes"], np.float32).reshape(-1, 10), m["w"], m["h"])
                      for m in self.meta]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import cv2
        i = self.idx[k]
        img = np.array(self.imgs[i])
        b = self.boxes[i].copy()
        if self.augment:
            rng = np.random
            if rng.rand() < 0.5:
                img = img[:, ::-1]
                if len(b):
                    b[:, [0, 2]] = SIZE - b[:, [2, 0]]
            # zoom / translate
            sc = np.exp(rng.uniform(np.log(0.75), np.log(1.4)))
            tx, ty = rng.uniform(-0.15, 0.15, 2) * SIZE
            M = np.array([[sc, 0, (1 - sc) * SIZE / 2 + tx], [0, sc, (1 - sc) * SIZE / 2 + ty]], np.float32)
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                 borderValue=(PAD_VALUE,) * 3)
            if len(b):
                area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                b[:, [0, 2]] = b[:, [0, 2]] * sc + M[0, 2]
                b[:, [1, 3]] = b[:, [1, 3]] * sc + M[1, 2]
                full = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                b[:, [0, 2]] = b[:, [0, 2]].clip(0, SIZE); b[:, [1, 3]] = b[:, [1, 3]].clip(0, SIZE)
                wh = b[:, 2:] - b[:, :2]
                vis = (wh[:, 0] * wh[:, 1]) / np.maximum(full, 1e-6)
                b = b[(vis > 0.5) & (wh[:, 0] >= 2) & (wh[:, 1] >= 2)]
            # colour jitter (brightness / contrast / saturation)
            f = img.astype(np.float32)
            f = f * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
            g = f.mean(2, keepdims=True)
            f = g + (f - g) * rng.uniform(0.6, 1.4)
            img = np.clip(f, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img.transpose(2, 0, 1)), b.astype(np.float32)


def collate(batch):
    import torch
    imgs = torch.from_numpy(np.stack([b[0] for b in batch]))
    return imgs, [torch.from_numpy(b[1]) for b in batch]
