"""Embedding index for face identification: replaces the 2020 MongoDB brute force.

Backends
  numpy  : exact brute-force cosine search (default, no dependencies)
  faiss  : exact IndexFlatIP (inner product on L2-normalised vectors) - same results, faster for large galleries
  mongo  : optional persistence/search in MongoDB (pymongo). Vectors are stored as binary float32 blobs (not one
           string field per dimension as in the original); search loads the vectors and uses numpy.

Original behaviour (kept for reference in legacy/Source/database.py): every stored 4096-d vector was a document with
4096 string fields; a query was compared with every document by *mean absolute difference* in a Python loop; if the
smallest distance exceeded a threshold (10) the face was treated as new, else the 5 nearest image paths were printed.
`identify(..., threshold)` reproduces that decision rule on cosine similarity instead of L1 distance.
"""
import numpy as np


def _norm(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class EmbeddingIndex:
    def __init__(self, dim, backend="numpy", mongo_uri=None, db="faces", collection="embeddings"):
        self.dim, self.backend = dim, backend
        self.vecs = np.zeros((0, dim), np.float32)
        self.meta = []
        self._faiss = None
        self._col = None
        if backend == "faiss":
            import faiss
            self._faiss = faiss.IndexFlatIP(dim)
        elif backend == "mongo":
            import pymongo
            self._col = pymongo.MongoClient(mongo_uri or "mongodb://localhost:27017")[db][collection]
            for d in self._col.find():
                self._append(np.frombuffer(d["vec"], np.float32), d["meta"], persist=False)
        elif backend != "numpy":
            raise ValueError(backend)

    def __len__(self):
        return len(self.meta)

    def _append(self, v, meta, persist=True):
        v = _norm(v).reshape(1, -1)
        self.vecs = np.concatenate([self.vecs, v]); self.meta.append(meta)
        if self._faiss is not None:
            self._faiss.add(v)
        if self._col is not None and persist:
            self._col.insert_one({"vec": v[0].tobytes(), "meta": meta})

    def add(self, vecs, metas):
        for v, m in zip(np.atleast_2d(vecs), metas):
            self._append(v, m)

    def search(self, q, k=5):
        """-> list of (meta, cosine_similarity), best first."""
        if not len(self):
            return []
        q = _norm(q).reshape(1, -1); k = min(k, len(self))
        if self._faiss is not None:
            sims, ids = self._faiss.search(q, k); sims, ids = sims[0], ids[0]
        else:
            s = (self.vecs @ q[0]); ids = np.argsort(-s)[:k]; sims = s[ids]
        return [(self.meta[i], float(s_)) for i, s_ in zip(ids, sims)]

    def identify(self, q, threshold, k=5):
        """Open-set decision: ('known', matches) if best similarity >= threshold else ('new', [])."""
        m = self.search(q, k)
        return ("known", m) if m and m[0][1] >= threshold else ("new", m)

    def save(self, path):
        np.savez(path, vecs=self.vecs, meta=np.array(self.meta, dtype=object), allow_pickle=True)

    @classmethod
    def load(cls, path, backend="numpy"):
        z = np.load(path, allow_pickle=True)
        ix = cls(z["vecs"].shape[1], backend)
        ix.add(z["vecs"], list(z["meta"]))
        return ix
