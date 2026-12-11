# Datasets: licences and how to obtain them (no data is redistributed here)

| Dataset | Used for | Terms | Source |
|---|---|---|---|
| WIDER FACE (Yang et al., CVPR 2016) | detector training and evaluation | non-commercial research use; images come from the web and keep their original copyright | official page / Google Drive archives (see `scripts/download_data.sh`) |
| ORL / AT&T Database of Faces (Samaria & Harter, 1994) | verification training and evaluation | free for research use, cite the paper; images of 40 volunteers photographed 1992-94 | Cambridge AT&T archive (see `scripts/download_data.sh`) |
| LFW (Huang et al., 2007) | optional zero-shot verification check | research use; cite the report | via the figshare mirror used by scikit-learn |

Pretrained references (not trained here): facenet-pytorch code is MIT. Its InceptionResnetV1 weights were trained
on VGGFace2 and CASIA-WebFace by the facenet-pytorch author; those datasets are research datasets with their own
terms, and the weights should be treated as research-only. MTCNN weights ship with facenet-pytorch (MIT repository,
derived from the original MTCNN models). The OpenCV Haar cascade ships with OpenCV (BSD/Apache).
Check these terms yourself before any commercial use.
