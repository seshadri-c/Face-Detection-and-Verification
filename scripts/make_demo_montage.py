"""Builds a demo scene from ORL images only: gallery/<subject>/{1..5}.png enrolled, plus a montage scene containing
held-out images (6,7) of two enrolled subjects and one never-enrolled subject. usage:
  python scripts/make_demo_montage.py <orl_root> <out_dir> [seed]"""
import os, sys
import numpy as np
from PIL import Image
from face_dv.ver.data import subject_split

orl, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_, _, test = subject_split(seed)           # use test subjects of that split (unseen by the model)
enrol, unknown = test[:2], test[2]
os.makedirs(out, exist_ok=True)
for s in enrol:
    d = os.path.join(out, "gallery", f"subject_{s + 1}"); os.makedirs(d, exist_ok=True)
    for k in range(1, 6):
        Image.open(os.path.join(orl, f"s{s + 1}", f"{k}.pgm")).convert("L").save(os.path.join(d, f"{k}.png"))
canvas = Image.new("L", (900, 420), 90)
for n, (s, k) in enumerate([(enrol[0], 6), (unknown, 6), (enrol[1], 7)]):
    im = Image.open(os.path.join(orl, f"s{s + 1}", f"{k}.pgm")).convert("L")
    im = im.resize((int(92 * 2.8), int(112 * 2.8)))
    canvas.paste(im, (30 + n * 290, 50))
canvas.convert("RGB").save(os.path.join(out, "scene.png"))
print("expected order left->right: subject_%d, unknown(subject_%d), subject_%d" % (enrol[0] + 1, unknown + 1, enrol[1] + 1))
