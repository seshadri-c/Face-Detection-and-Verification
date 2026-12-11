# Evaluation protocol, deviations and limitations

## What the 2020 report did (and did not) do
* Detection: a YOLO-style network trained on WIDER FACE (report split 40/10/50 train/val/test); only qualitative
  figures were shown. No AP, no speed table. The detector code was never committed.
* Verification: a Siamese network on ORL; "results" were four hand-picked test pairs (distances 0.006, 0.007 for
  same-person; 0.019, 0.036 for different-person) and a batch-of-4 prediction time. No ROC, no EER, no threshold
  selection on held-out data, and the random train/val/test split was over *images*, so the same subjects were
  in training and test (not identity-disjoint). Those numbers are therefore not comparable to anything below.

## Detection protocol (WIDER FACE)
* Train: official WIDER FACE *train* split (12,880 images). 500 train images (fixed seed) are held out for epoch
  selection (`best_holdout.pt`); the rest are used for training. **WIDER val is never used for selection or tuning.**
* Test: official WIDER FACE *val* split (3,226 images), standard Easy / Medium / Hard AP at IoU 0.5.
  Ground truth and the Easy/Medium/Hard "keep" lists come from the official `eval_tools` archive.
  The evaluator (`face_dv/det/widereval.py`) is our own numpy reimplementation of the official procedure
  (global score min-max normalisation, max-overlap matching, +1-pixel IoU convention, ignore handling for faces
  outside the subset, 1000 score thresholds, VOC all-point AP). It is *not* the MATLAB tool itself; it is
  unit-tested (tests/test_widereval.py), sanity-checked on the real val ground truth (`scripts/sanity_eval.py`:
  GT boxes as predictions give AP 0.9999 on all three subsets, boxes shifted below IoU 0.5 give ~0) and compared line by
  line with the official MATLAB `evaluation.m` / `norm_score.m` / `boxoverlap.m`. **The MATLAB tool was not executed**, so
  bit-exact parity with it is unverified; absolute numbers may differ in the 3rd decimal.
  We additionally report an "exact ranking" AP (same matching rules, but AP from the full global score ranking instead of the
  1000-threshold grid): the official grid works on min-max normalised scores and loses resolution at the top of the curve
  for detectors whose objectness saturates near 1, which understates AP (by 0.01-0.04 here).
  Test-set labels of WIDER FACE are hidden, so val is the standard reporting split; numbers are val numbers.
* Inference: image letterboxed to 416x416 (aspect preserved, grey padding), score threshold 0.005, NMS IoU 0.45,
  boxes mapped back to original pixels. Single scale, no flip / multi-scale testing.
* Speed: GPU latency (batch 1, includes decode+NMS, fp32 and fp16, random input, 200 runs after warm-up),
  batch-32 throughput, CPU (4 threads, batch 1). GPU model is recorded in the result JSON; speeds are not comparable
  across different cards.
* Seeds: one training seed per detector variant (GPU budget); no variance is reported for detection.
  Differences of ~0.01 AP between variants should not be over-interpreted.

### Anchors
The report's anchors (10,13), (16,30), (33,23) are in input pixels of a 416x416 input. They are tiny: WIDER FACE
faces after letterboxing 1024-px-wide images to 416 px have a median side of roughly the numbers in
`results/anchor_stats.json`; the anchors cover only the smallest faces and every other face must be reached through
the exponential width/height regression. We therefore train two variants with an identical recipe:
`paper` (the three report anchors) and `kmeans` (3 anchors from k-means with distance 1-IoU on WIDER train boxes
in 416-letterboxed pixels). The k-means variant is a change in the method and is labelled as such everywhere.

### Deviations from the report's detector
* PyTorch instead of Keras. 5x5 conv + 2x2 max-pool stack as in the report (5 pools -> 13x13), but with BatchNorm +
  LeakyReLU instead of plain tanh (tanh without normalisation trains poorly from scratch), then two extra conv layers
  and a linear 1x1 prediction. The report's "multi-scale feature map / up-sampling" description is ambiguous and is
  not reproduced: this detector is single-scale (as the task states).
* One class, so 5 outputs per anchor (tx, ty, tw, th, objectness) instead of 6.
* Loss: YOLOv2-style (BCE for centre offsets, log-space MSE for width/height with small-box up-weighting,
  objectness BCE with an ignore region, IoU>0.5 to any GT) rather than the report's plain MSE.
* Training boxes marked `invalid` in WIDER and boxes smaller than 2 px at 416 scale are dropped from training.
  They are *not* dropped from evaluation (the official evaluator handles them).
* Known structural limit: one box per (cell, anchor). With a 32-px cell, crowded small faces collide and the later
  face wins; this caps recall on Hard. Reporting that cap honestly is part of the point of this repo.

### Reference detectors (context only, not trained by us)
* MTCNN (facenet-pytorch, MIT code; weights from the same project) at library defaults and with relaxed thresholds,
  OpenCV Haar cascade (frontal face, BSD/Apache licence bundled with OpenCV). They run at original resolution
  (variable size), so their speed is not comparable to our fixed 416 input.
  MTCNN's score range (probabilities of its last stage) is truncated by its thresholds, so its AP is a lower bound
  relative to a detector that outputs low-confidence boxes.

## Verification protocol (ORL)
* Data: ORL / AT&T Database of Faces, 40 subjects x 10 images (112x92, grayscale).
* Splits: subject-disjoint 28 train / 6 val / 6 test subjects, repeated for 10 random subject permutations (seeds
  0-9); each split trains a fresh model. Reported: mean +- std over splits. Splits overlap in which subjects land in
  test (40 subjects only), so the std reflects split variability, not independent samples.
* Pairs: for val and test, **all** unordered image pairs among the split's subjects: 6 subjects x 10 images ->
  270 genuine and 1,500 impostor pairs. Highly imbalanced, hence AUC/EER/TAR@FAR as the headline and balanced accuracy
  next to plain accuracy.
* Threshold: chosen on the validation pairs only (maximum balanced accuracy), then applied unchanged to test.
  Checkpoint selection (best step) uses validation EER only. Test pairs are touched once, at the end.
* Metrics: ROC / AUC (trapezoid over all thresholds), EER, accuracy and balanced accuracy at the val threshold,
  TAR at FAR 1% and 10%.
* Models: (i) `contrastive` and (ii) `triplet` (batch-hard) metric learning with cosine scoring,
  (iii) `bce`: original-style formulation (|e1-e2| + sigmoid same/different head, here with a 128-d sigmoid embedding
  instead of 4096-d and global-average pooling). P x K batches (14 subjects x 4 images), flip/affine/brightness augmentation.
  Input is the native 112x92 grayscale, not the report's 256x256 upsampling.
* Baselines: raw pixels (56x46, mean-centred, cosine), PCA / eigenfaces (30 and 100 components, fit on training
  subjects only), pretrained FaceNet InceptionResnetV1 (VGGFace2 weights, zero-shot, grayscale ORL replicated to 3
  channels, upsampled to 160x160). The pretrained model was trained on 3.3M images of other identities and is *not*
  trained or tuned on ORL; a comparison to it is a comparison to a model with vastly more training data.
* Limits: ORL is small, near-frontal, cooperative, plain-background; saturated numbers there do not transfer to
  unconstrained verification. LFW is reported separately (see README) only if the download was possible.

## Identification / index
`face_dv/index.py` performs exact cosine nearest-neighbour search (numpy or FAISS flat, identical results,
tested). The decision threshold of the open-set demo must come from validation pairs; the checkpoints store theirs.
