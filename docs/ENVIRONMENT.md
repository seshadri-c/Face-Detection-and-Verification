# Environment

Tested: Python 3.10.12, Linux x86_64, NVIDIA GTX 1080 Ti / RTX 2080 Ti (driver with CUDA >= 12.1).

```bash
python3 -m venv venv && . venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.2.2 torchvision==0.17.2
pip install $(grep -v -e '^#' -e facenet requirements.txt)
pip install --no-deps facenet-pytorch==2.6.0        # reference baselines only (MTCNN, FaceNet weights)
python -m pytest -q                                  # CPU, ~1 min
```
`faiss-cpu` is optional (index backend `faiss`); `pymongo` is only needed for the optional MongoDB backend
(`EmbeddingIndex(dim, "mongo", mongo_uri=...)`, needs a running MongoDB; that backend is not covered by the tests).
Training scripts exit if CUDA is not available (no silent CPU fallback).
FaceNet weights (`20180402-114759-vggface2.pt`) are downloaded by facenet-pytorch on first use into `$TORCH_HOME/checkpoints`.
