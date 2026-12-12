# Checkpoints

Weights are research artefacts trained on small/academic datasets (WIDER FACE, ORL); see ../docs/PRIVACY_AND_BIAS.md and ../data/LICENCES.md before reuse.
Only `split0` of the verification models is released (one subject split); all 10 splits' metrics are in `results/`.

| File | Size | sha256 | What | Evaluate | Link |
|---|---|---|---|---|---|
| detector_paper_anchors.pt | 27.0 MB | `39a6f851430275f77a1c443b7ec9a06912e211d17568640c11a21fa847dbf2f2` | YOLO-style face detector, anchors (10,13),(16,30),(33,23) as in the 2020 report | `python -m face_dv.det.evaluate --method ours --ckpt detector_paper_anchors.pt --val_cache data/cache/val --wider data/wider --out results/det_ours_paper.json` | [release](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints) |
| detector_kmeans_anchors.pt | 27.0 MB | `67df3f8c1befdd0bb86fcd0672f6a92f00ba6e715ff458af9afffc1896755e42` | same detector, anchors (3.2,4.1),(6.9,8.9),(19.5,24.4) from k-means on WIDER train boxes (a change to the method) | `python -m face_dv.det.evaluate --method ours --ckpt detector_kmeans_anchors.pt --val_cache data/cache/val --wider data/wider --out results/det_ours_kmeans.json` | [release](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints) |
| siamese_orl_contrastive_split0.pt | 2.0 MB | `36f4672d2e038e37c3609b30c7386dcdb747f2018b7cf7778b3e46e1c66cb004` | ORL embedding net, contrastive loss, config low_lr_long, trained on the 28 train subjects of subject split seed 0; carries its validation-chosen cosine threshold | `python -m face_dv.ver.lfw --siamese checkpoints/siamese_orl_contrastive_split0.pt ... ; demo.py` | [release](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints) |
| siamese_orl_triplet_split0.pt | 2.0 MB | `def166c86c25f7dbb6912cef9d6b54a9e387e52c21efcea46ac6e915181a0969` | ORL embedding net, batch-hard triplet loss, config low_lr_long, split seed 0 | `demo.py verify/identify; face_dv.ver.lfw` | [release](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints) |
| siamese_orl_bce_split0.pt | 2.0 MB | `f08f6f0e770320d9a8fc1e8d79b499325f1fb4b4f1a3bf248c3ba136e045f915` | ORL original-style abs-diff + sigmoid head (BCE), default config, split seed 0; scores pairs with its learned head (not usable with the cosine index) | `python -m face_dv.ver.train ... (reproduces all splits)` | [release](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints) |

Verify: `cd checkpoints && sha256sum -c SHA256SUMS`.

## Model card (detectors)
Input 416x416 RGB letterboxed; output 13x13x3 boxes (single class, face); 6.7 M parameters; single scale; trained on WIDER FACE train (12,380 images, 500 held out for epoch selection), 100 epochs, Adam + one-cycle LR, AMP, flip/zoom/colour augmentation. Known failure modes: faces smaller than ~10 px, crowds (one box per cell/anchor), strong blur/occlusion. Numbers: ../results/RESULTS.md.

## Model card (verification)
112x92 grayscale input, 128-d embedding (cosine), 5 conv blocks, ~0.5 M parameters; trained on 28 ORL subjects only (280 images). Does not generalise to unconstrained faces (LFW accuracy 0.69-0.71 zero-shot). Not suitable for any real identification or access-control use. No demographic evaluation was performed; ORL is small, near-frontal and demographically narrow.
