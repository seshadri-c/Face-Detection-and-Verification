# Face Detection and Verification (v2)

A reproducible re-implementation, in PyTorch, of the 2020 project "Real-Time Face Detection and Verification":
a YOLO-style single-scale face detector, a Siamese verification network, and an embedding index for identifying
faces against an enrolled gallery. The 2020 repository only contained Python-2 Keras verification code and a
MongoDB brute-force search; the detector described in the report was never committed and the report contained no
quantitative evaluation (no AP, no ROC/EER, and an image-level instead of identity-disjoint split). This version
trains both models and evaluates them with standard protocols. **The numbers below are the ones we measured, including the
unflattering ones.** The original files are kept in [`legacy/`](legacy/).

## Results (measured; protocol details in [docs/PROTOCOL.md](docs/PROTOCOL.md), raw JSON in `results/`)

### Detection: WIDER FACE val, AP@IoU 0.5, official Easy / Medium / Hard subsets
Single training seed per detector. Evaluator = our numpy reimplementation of the official protocol (not the MATLAB tool).

| Model | Easy | Medium | Hard | Exact-ranking AP (E / M / H) | Speed |
|---|---|---|---|---|---|
| **Ours, k-means anchors** (6.7 M params) | 0.649 | 0.507 | 0.238 | 0.673 / 0.519 / 0.243 | 3.3 ms/img GPU (bs 1, fp16, incl. NMS), 680 img/s (bs 32), 45 ms CPU (4 threads) |
| **Ours, paper anchors** (10,13),(16,30),(33,23) | 0.571 | 0.440 | 0.206 | 0.607 / 0.459 / 0.214 | same network, same speed |
| MTCNN, library defaults (reference, not ours) | 0.799 | 0.760 | 0.493 | 0.801 / 0.760 / 0.494 | 166 ms/img (original resolution, GPU, incl. pre/post) |
| MTCNN, relaxed thresholds (reference) | 0.822 | 0.799 | 0.552 | 0.825 / 0.800 / 0.553 | 280 ms/img |
| OpenCV Haar cascade (reference) | 0.429 | 0.383 | 0.190 | 0.429 / 0.384 / 0.190 | 78 ms/img (CPU) |

Our rows are the epoch (60 of 100) with best AP on 500 held-out *train* images; last-epoch (100) results are in `results/`
(0.611/0.493/0.236 and 0.514/0.419/0.201: later epochs overfit). GPU = GTX 1080 Ti shared with other jobs.
Technical report: [docs/REPORT.pdf](docs/REPORT.pdf) (source in `docs/report/report.tex`).

Plot: [docs/det_pr_curves.png](docs/det_pr_curves.png). Full table: [results/RESULTS.md](results/RESULTS.md).

Take-aways: (1) the data-derived anchors help clearly on Easy/Medium (+0.08/+0.07 AP, one seed each; the Hard gap is smaller), but neither variant
approaches a dedicated multi-scale face detector: MTCNN is 0.15-0.3 AP higher on every subset, at ~50-80x the latency. (2) The detector beats the
Haar cascade and runs at ~300 images/s per GPU stream, which is the "real-time" claim of the original report - at much lower accuracy than the standard
references. (3) Hard AP is capped by design (13x13 grid, one box per cell/anchor, median face ~6.5x8 px at 416).

### Verification: ORL, subject-disjoint 28/6/6 splits, 10 random splits (mean +- std)
Threshold chosen on validation pairs only; test pairs = every pair among the 6 test subjects (270 genuine / 1,500 impostor).

| Method | AUC | EER | Acc. @val threshold | Balanced acc. | TAR @ FAR 1% |
|---|---|---|---|---|---|
| Siamese, triplet (val-tuned config) | 0.950 +- 0.023 | 0.116 +- 0.042 | 0.878 +- 0.064 | 0.866 +- 0.039 | 0.603 +- 0.120 |
| Siamese, triplet (a-priori config) | 0.948 +- 0.017 | 0.125 +- 0.030 | 0.907 +- 0.034 | 0.874 +- 0.033 | 0.644 +- 0.091 |
| Siamese, contrastive (val-tuned) | 0.924 +- 0.022 | 0.156 +- 0.030 | 0.845 +- 0.059 | 0.830 +- 0.047 | 0.484 +- 0.095 |
| Siamese, contrastive (a-priori) | 0.896 +- 0.039 | 0.188 +- 0.055 | 0.810 +- 0.108 | 0.806 +- 0.071 | 0.526 +- 0.116 |
| Siamese, original-style `abs-diff + sigmoid` head (BCE) | 0.790 +- 0.059 | 0.249 +- 0.058 | 0.723 +- 0.103 | 0.744 +- 0.070 | 0.019 +- 0.024 |
| Raw pixels (56x46, cosine) | 0.961 +- 0.024 | 0.107 +- 0.035 | 0.879 +- 0.048 | 0.880 +- 0.032 | 0.640 +- 0.142 |
| PCA / eigenfaces (100 comps, train subjects only) | 0.958 +- 0.025 | 0.111 +- 0.031 | 0.881 +- 0.038 | 0.881 +- 0.041 | 0.617 +- 0.131 |
| Pretrained FaceNet (VGGFace2), zero-shot | 1.000 +- 0.000 | 0.002 +- 0.006 | 0.994 +- 0.008 | 0.985 +- 0.020 | 0.997 +- 0.010 |

Honest reading: with only 28 training identities (280 images) our from-scratch Siamese networks **do not beat a
raw-pixel or PCA baseline** on ORL, and the original `|e1-e2| + sigmoid` formulation is clearly the worst. The
pretrained FaceNet, trained on millions of other faces, is essentially perfect on ORL. The metric-learning losses
(triplet > contrastive > BCE) matter more than the hyper-parameter sweep (7 configurations, selected on validation EER,
see `results/ver_tune.json`; differences between configurations are within split noise). The "val-tuned" rows carry a
small selection leak because validation subjects of one split are test subjects of another (disclosed in `face_dv/ver/tune.py`).

LFW pairs (zero-shot, 10-fold, no alignment beyond funneling): FaceNet 0.993 accuracy; our ORL-trained models 0.69-0.71
(raw pixels 0.62) - i.e. they do not transfer to unconstrained faces. Table: [results/RESULTS.md](results/RESULTS.md).

### Demo (qualitative, dataset images only)
`demo.py identify` on a montage built from three held-out ORL images (two enrolled subjects from the gallery, one never enrolled): our detector
(both anchor variants) finds all three faces; the triplet checkpoint with its validation-chosen threshold (cosine 0.633) correctly names one
enrolled subject and correctly rejects the stranger but misses the other enrolled subject (similarity 0.53-0.55 < threshold): one of two enrolled
faces was missed. This is one example, not an evaluation. No demo images are committed (WIDER FACE / ORL terms).

## What was built

| Component | Where |
|---|---|
| YOLO-style detector (416x416 -> 13x13, 3 anchors), loss, training, WIDER FACE evaluation, speed | `face_dv/det/` |
| Official-protocol WIDER FACE evaluator (numpy) + sanity checks | `face_dv/det/widereval.py`, `scripts/sanity_eval.py` |
| Siamese / metric networks (contrastive, triplet, BCE-head), subject-disjoint splits, ROC/AUC/EER, baselines, LFW | `face_dv/ver/` |
| Embedding index (numpy / FAISS / optional MongoDB) | `face_dv/index.py` |
| Detect-then-identify demo | `demo.py` |
| Original 2020 code and figures | `legacy/` |

Anchors: the report's anchors (10,13), (16,30), (33,23) are tiny for a 416 input. k-means on WIDER FACE train
boxes (see `results/anchor_stats.json`) gives (3.2,4.1), (6.9,8.9), (19.5,24.4) with mean best-anchor IoU 0.62 vs 0.39 for the
report's anchors; both variants were trained and are reported separately (the k-means one is a change to the method).
The median WIDER FACE training face is about 6.5x8 px after letterboxing to 416, which together with one box per
(cell, anchor) on a 32-px grid explains the low Medium/Hard AP: this architecture is structurally limited on this benchmark.

## Index replacing MongoDB
2020: each embedding (4096-d) was stored as a MongoDB document with one string field per dimension and every query
looped over all documents computing mean absolute difference; a face was "new" if the best distance exceeded a threshold
and otherwise the 5 closest image paths were printed (kept in `legacy/Source/database.py`). Now `EmbeddingIndex` does exact cosine search
over L2-normalised vectors (numpy or FAISS flat, same results, tested) with the same open-set rule
(`identify(q, threshold)`), plus an optional MongoDB backend that stores vectors as binary blobs. The numpy and FAISS backends are tested and agree; the MongoDB backend is untested.

## Quickstart
```bash
# environment (details: docs/ENVIRONMENT.md)
python3 -m venv venv && . venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.2.2 torchvision==0.17.2
pip install $(grep -v -e '^#' -e facenet requirements.txt) && pip install --no-deps facenet-pytorch==2.6.0
python -m pytest -q

# data (not redistributed; read data/LICENCES.md) and everything else, sequentially on one GPU
bash scripts/run_all.sh          # download, cache, train both detectors, evaluate, ORL experiments, results/RESULTS.md

# or step by step
bash scripts/download_data.sh
python -m face_dv.det.make_cache --wider data/wider --out data/cache
python -m face_dv.det.train --cache data/cache/train --out runs/det_kmeans --anchors data/cache/anchors_kmeans.json --epochs 100
python -m face_dv.det.evaluate --method ours --ckpt runs/det_kmeans/best_holdout.pt --val_cache data/cache/val --wider data/wider --out results/det_ours_kmeans.json
python -m face_dv.ver.train --orl data/orl --out results/ver_siamese_default.json --save_dir runs/ver
python -m face_dv.ver.baselines --orl data/orl --out results/ver_baselines.json
python -m face_dv.ver.lfw --root data/lfw/lfw_funneled --pairs data/lfw/pairs.txt --siamese runs/ver/siamese_triplet_split0.pt --out results/lfw.json
python scripts/aggregate_results.py

# inference from a checkpoint (dataset images only)
python scripts/make_demo_montage.py data/orl demo_data 0
python demo.py identify --image demo_data/scene.png --gallery demo_data/gallery \
    --det_ckpt checkpoints/detector_kmeans_anchors.pt --emb_ckpt checkpoints/siamese_orl_triplet_split0.pt --out out.png
python demo.py verify --a face1.png --b face2.png --emb_ckpt checkpoints/siamese_orl_triplet_split0.pt
```
`run_all.sh` runs the 100-epoch default for the detectors; the hyper-parameter sweep (`face_dv/ver/tune.py`) is separate and its
chosen configs are `contrastive=low_lr_long,triplet=low_lr_long` (`python -m face_dv.ver.train --config ...`).

## Checkpoints
See [checkpoints/README.md](checkpoints/README.md) (names, sizes, sha256, model cards, how to evaluate). Links: [download](https://github.com/seshadri-c/Face-Detection-and-Verification/releases/tag/v2.0-checkpoints).

## Limitations
* Detection: one seed per variant; single scale; 13x13 grid caps recall on small/crowded faces; evaluated with our reimplementation of the
  official WIDER tool (`docs/PROTOCOL.md`); WIDER val used as the test set (its labels are public, test labels are not).
  Epoch selection used 500 held-out *train* images, never val.
* Verification: ORL is tiny and clean; 10 random splits share subjects, so the std is split variability. No demographic analysis; see
  [docs/PRIVACY_AND_BIAS.md](docs/PRIVACY_AND_BIAS.md). Not for any real access-control or identification decision.
* Demo: uses dataset images only. No personal face images are included in this repository.

## Licences and citation
Code: see `LICENSE` (to be chosen by the repository owner; none was present in the original repository). Datasets keep their own
licences (`data/LICENCES.md`): WIDER FACE (non-commercial research), ORL/AT&T (research use), LFW (research use). Pretrained references:
facenet-pytorch (MIT code; weights trained on VGGFace2). If you use this work please also cite WIDER FACE (Yang et al., CVPR 2016), ORL
(Samaria & Harter, 1994), LFW (Huang et al., 2007), FaceNet (Schroff et al., 2015), YOLO (Redmon et al.) and the original report by
Dhriti Saha and Seshadri Mazumder (IIIT Hyderabad).

## Licence

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models used here keep their own licences; no dataset is redistributed. Trained weights follow the terms of the data they were trained on (see the checkpoint cards).
