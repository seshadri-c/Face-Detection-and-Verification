# Real-Time Face Detection and Verification

An end-to-end pipeline for detecting faces and verifying identity in real time. Detection uses a modified YOLO-style network; verification uses a Siamese network that maps a face to a 4096-dimensional vector, and the vectors are stored in a MongoDB (NoSQL) database so a new face can be matched against previously seen faces. The Siamese model was trained on the ORL faces dataset; detection was trained on WIDER FACE.

<p align="center">
  <img src="legacy/docs_figs/face_detection_results.png" width="90%" alt="Face detection results with green boxes"><br>
  <em>Face detection outputs (Figure 2 of the report).</em>
</p>

## Method

**Detection.** Images are resized to 416x416x3, ground-truth boxes are assigned to a 13x13 grid using three anchors ((10,13), (16,30), (33,23)) chosen by IOU, giving a 13x13x18 target (reshaped to 13x13x3x6). The network is a stack of 5x5 convolutions (tanh) with 2x2 max-pooling and a linear final Conv2D, trained with Adam and a YOLO-style loss (coordinate, IOU/objectness and classification terms).

**Verification.** Face images are converted to grayscale 256x256. A shared base network (convolution + batch normalisation blocks, 3x3 kernels, ReLU, filters 16 to 192, then a 4096-unit sigmoid dense layer) embeds two faces; the absolute difference of the embeddings goes through a sigmoid dense layer that outputs same/different.

<p align="center">
  <img src="legacy/docs_figs/siamese_model.png" width="60%" alt="Siamese model diagram"><br>
  <em>The Siamese model (Figure 1 of the report).</em>
</p>

**Database.** Each embedding is stored in MongoDB (via PyMongo) with its image path. A new embedding is compared with all stored ones by mean absolute difference; if the smallest distance exceeds a threshold the face is treated as new and inserted, otherwise the paths of the 5 closest matches are returned.

## Dataset

- WIDER FACE for detection (32,203 images, 393,703 faces).
- ORL Database of Faces for verification (40 subjects, 10 images each, 92x112 grayscale).

Neither dataset is included in this repository.

## Results

From the report: verification on test pairs gave small distances for same-person pairs (0.00598 and 0.00742 for two matching pairs) and larger distances for different-person pairs (0.01924 and 0.03567). Siamese prediction took 2.67 s for a batch of 4, and insertion time into the database grows roughly logarithmically with the number of stored samples.

<p align="center">
  <img src="legacy/docs_figs/db_insertion_time.png" width="55%" alt="Database insertion time versus number of samples"><br>
  <em>Database insertion time versus number of image samples (Figure 3 of the report).</em>
</p>

## Repository structure

```
Source/models.py         base network and Siamese network (Keras)
Source/generator_28.py   image generator for verification (grayscale 256x256)
Source/database.py       MongoDB feature store, nearest-match search and insertion
Source/main.py           builds the database by inserting embeddings of random images
legacy/docs_figs/                    figures used in this README (from the report)
```

The detection network and training code described in the report are not part of this repository; `Source/` contains the verification and database code.

## How to run

Inferred from the code (Python 2-style source with Keras, OpenCV, pandas, NumPy and PyMongo): start a local MongoDB, point `DATA_PATH` in `generator_28.py` to a folder of per-subject image directories (for example ORL), place trained weights at `models/saimese_weights.h5` and `models/base_weights.h5`, then run `python main.py` from `Source/`. Pretrained weights are not in the repository.

## Report

[Real-Time Face Detection and Verification report (PDF, Google Drive)](https://drive.google.com/file/d/1q1UrPykZiGir1UyEz16JJm7-CIuIkBSv/view?usp=sharing)

## Authors

Dhriti Saha and Seshadri Mazumder (IIIT Hyderabad), as listed in the report. More work: [seshadri-c.github.io](https://seshadri-c.github.io)
