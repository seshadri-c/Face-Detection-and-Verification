#!/usr/bin/env bash
# Copies final weights into checkpoints/ under release names and writes SHA256SUMS.
# usage: stage_checkpoints.sh <runs_dir>
set -euo pipefail
RUNS=${1:-runs}; mkdir -p checkpoints
cp $RUNS/det_paper/best_holdout.pt   checkpoints/detector_paper_anchors.pt
cp $RUNS/det_kmeans/best_holdout.pt  checkpoints/detector_kmeans_anchors.pt
for l in contrastive triplet bce; do cp $RUNS/ver/siamese_${l}_split0.pt checkpoints/siamese_orl_${l}_split0.pt; done
(cd checkpoints && sha256sum *.pt > SHA256SUMS && ls -l *.pt)
