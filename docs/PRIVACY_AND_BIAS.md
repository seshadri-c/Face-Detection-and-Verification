# Privacy, bias and appropriate use

This repository is a teaching/benchmark codebase for face detection and verification. It contains no personal
images: all pictures used in tests, figures and demos come from WIDER FACE, ORL or LFW, and only under their
research terms. Do not add images of real people to the repository or to the demo gallery without their consent.

Limits you should assume:
* **Demographics.** ORL has 40 volunteers photographed in one lab in the early 1990s (mostly male, mostly young,
  mostly white, near-frontal, plain background). WIDER FACE is web imagery with its own selection biases.
  Nothing here measures error rates across skin tone, gender or age. Face recognition systems are known to have
  uneven error rates across demographic groups; the numbers in this repository do not speak to that.
* **Operating point.** The verification threshold is chosen on a small validation set and is only valid for the
  data distribution it was chosen on. A threshold from ORL must not be used for any real access decision.
* **Scale of evaluation.** ORL test sets here have 6 subjects (270 genuine / 1,500 impostor pairs). Error bars are
  split variability, not population estimates. Zero errors on ORL says nothing about large-scale identification.
* **Detector.** The YOLO-style detector is single scale and was trained on WIDER FACE only; it misses many small
  and crowded faces (see the Hard numbers). It must not be used to conclude that "no face is present".
* **Pretrained baselines** (FaceNet VGGFace2) inherit the biases and consent issues of their training data.
* **Intended use**: research, teaching, benchmarking. Not intended for surveillance, access control, law
  enforcement or any decision about individuals. Biometric data processing is regulated in many jurisdictions.
