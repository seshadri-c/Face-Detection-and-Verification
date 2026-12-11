#!/usr/bin/env bash
# One-command reproduction on a single GPU machine (sequential). On a cluster, run the stages as separate jobs.
#   bash scripts/run_all.sh            (env: DATA=data  OUT=runs  EPOCHS=60)
set -euo pipefail
DATA=${DATA:-data}; OUT=${OUT:-runs}; EPOCHS=${EPOCHS:-60}; mkdir -p results $OUT
export DATA
bash scripts/download_data.sh
python -m face_dv.det.make_cache --wider $DATA/wider --out $DATA/cache          # caches + k-means anchors
for V in paper kmeans; do
  A=paper; [ $V = kmeans ] && A=$DATA/cache/anchors_kmeans.json
  python -m face_dv.det.train --cache $DATA/cache/train --out $OUT/det_$V --anchors $A --epochs $EPOCHS
  python -m face_dv.det.evaluate --method ours --ckpt $OUT/det_$V/best_holdout.pt --val_cache $DATA/cache/val \
      --wider $DATA/wider --out results/det_ours_$V.json
done
for M in mtcnn mtcnn_relaxed haar; do
  python -m face_dv.det.evaluate --method $M --wider $DATA/wider --out results/det_ref_$M.json
done
python -m face_dv.ver.train --orl $DATA/orl --out results/ver_siamese.json --save_dir $OUT/ver
python -m face_dv.ver.baselines --orl $DATA/orl --out results/ver_baselines.json
python scripts/aggregate_results.py
