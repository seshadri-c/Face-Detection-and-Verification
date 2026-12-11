"""Writes checkpoints/README.md (table with sizes + sha256 from SHA256SUMS, model cards). usage: python scripts/make_checkpoint_readme.py"""
import os, hashlib
D = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
cards = {
 "detector_paper_anchors.pt": ("YOLO-style face detector, anchors (10,13),(16,30),(33,23) as in the 2020 report", "python -m face_dv.det.evaluate --method ours --ckpt detector_paper_anchors.pt --val_cache data/cache/val --wider data/wider --out results/det_ours_paper.json"),
 "detector_kmeans_anchors.pt": ("same detector, anchors (3.2,4.1),(6.9,8.9),(19.5,24.4) from k-means on WIDER train boxes (a change to the method)", "python -m face_dv.det.evaluate --method ours --ckpt detector_kmeans_anchors.pt --val_cache data/cache/val --wider data/wider --out results/det_ours_kmeans.json"),
 "siamese_orl_contrastive_split0.pt": ("ORL embedding net, contrastive loss, config low_lr_long, trained on the 28 train subjects of subject split seed 0; carries its validation-chosen cosine threshold", "python -m face_dv.ver.lfw --siamese checkpoints/siamese_orl_contrastive_split0.pt ... ; demo.py"),
 "siamese_orl_triplet_split0.pt": ("ORL embedding net, batch-hard triplet loss, config low_lr_long, split seed 0", "demo.py verify/identify; face_dv.ver.lfw"),
 "siamese_orl_bce_split0.pt": ("ORL original-style abs-diff + sigmoid head (BCE), default config, split seed 0; scores pairs with its learned head (not usable with the cosine index)", "python -m face_dv.ver.train ... (reproduces all splits)"),
}
sums = {}
p = os.path.join(D, "SHA256SUMS")
for l in open(p):
    h, n = l.split(); sums[n] = h
out = ["# Checkpoints", "",
 "Weights are research artefacts trained on small/academic datasets (WIDER FACE, ORL); see ../docs/PRIVACY_AND_BIAS.md and ../data/LICENCES.md before reuse.",
 "Only `split0` of the verification models is released (one subject split); all 10 splits' metrics are in `results/`.", "",
 "| File | Size | sha256 | What | Evaluate | Link |", "|---|---|---|---|---|---|"]
for n, (what, ev) in cards.items():
    f = os.path.join(D, n)
    if os.path.exists(f):
        out.append(f"| {n} | {os.path.getsize(f)/1e6:.1f} MB | `{sums.get(n, '?')}` | {what} | `{ev.replace(chr(124), chr(92)+chr(124))}` | TBD-after-upload |")
out += ["", "Verify: `cd checkpoints && sha256sum -c SHA256SUMS`.", "",
 "## Model card (detectors)", "Input 416x416 RGB letterboxed; output 13x13x3 boxes (single class, face); 6.7 M parameters; single scale; trained on WIDER FACE train "
 "(12,380 images, 500 held out for epoch selection), 100 epochs, Adam + one-cycle LR, AMP, flip/zoom/colour augmentation. Known failure modes: faces smaller than ~10 px, "
 "crowds (one box per cell/anchor), strong blur/occlusion. Numbers: ../results/RESULTS.md.", "",
 "## Model card (verification)", "112x92 grayscale input, 128-d embedding (cosine), 5 conv blocks, ~0.5 M parameters; trained on 28 ORL subjects only (280 images). Does not generalise to "
 "unconstrained faces (LFW accuracy 0.69-0.71 zero-shot). Not suitable for any real identification or access-control use. No demographic evaluation was performed; ORL is "
 "small, near-frontal and demographically narrow."]
open(os.path.join(D, "README.md"), "w").write("\n".join(out) + "\n")
