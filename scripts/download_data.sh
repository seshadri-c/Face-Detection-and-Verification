#!/usr/bin/env bash
# Downloads datasets into $DATA (default ./data). Datasets are NOT redistributed; read each licence.
#   ORL / AT&T Database of Faces : free for research use, cite Samaria & Harter 1994 (see data/LICENCES.md)
#   WIDER FACE                   : non-commercial research only (Yang et al., CVPR 2016)
#   LFW (optional)               : research use, cite Huang et al. 2007
set -euo pipefail
DATA=${DATA:-data}
mkdir -p "$DATA"; cd "$DATA"
if [ ! -d orl ]; then
  curl -L -o att_faces.zip https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip
  mkdir -p orl && unzip -q att_faces.zip -d orl && rm att_faces.zip
fi
drive_get() { curl -L -C - -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
mkdir -p wider; cd wider
[ -d wider_face_split ] || { curl -L -o split.zip http://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/support/bbx_annotation/wider_face_split.zip; unzip -q split.zip; rm split.zip; }
# official image archives are on Google Drive (ids published on the WIDER FACE page)
[ -d WIDER_train ] || { drive_get 15hGDLhsx8bLgLcIRD5DhYt5iBxnjNF1M WIDER_train.zip; unzip -q WIDER_train.zip; rm WIDER_train.zip; }
[ -d WIDER_val ]   || { drive_get 1GUCogbp16PMGa39thoMMeWxp7Rp5oM8Q WIDER_val.zip;   unzip -q WIDER_val.zip;   rm WIDER_val.zip; }
# official evaluation ground truth (easy/medium/hard subsets) from the WIDER FACE eval_tools archive
[ -d eval_tools ] || { curl -L -o eval_tools.zip http://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/support/eval_script/eval_tools.zip; unzip -q eval_tools.zip; rm eval_tools.zip; }
echo done
