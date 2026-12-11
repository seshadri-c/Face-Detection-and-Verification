import numpy as np
import pytest
from face_dv.index import EmbeddingIndex


def make(backend):
    rng = np.random.RandomState(0)
    v = rng.randn(50, 16)
    ix = EmbeddingIndex(16, backend)
    ix.add(v, [f"id{i}" for i in range(50)])
    return ix, v


@pytest.mark.parametrize("backend", ["numpy", "faiss"])
def test_exact_nearest(backend):
    ix, v = make(backend)
    for i in (0, 7, 49):
        (meta, sim), *_ = ix.search(v[i] + 0.01, k=3)
        assert meta == f"id{i}" and sim > 0.99


def test_backends_agree():
    a, v = make("numpy"); b, _ = make("faiss")
    q = np.random.RandomState(1).randn(16)
    assert [m for m, _ in a.search(q, 5)] == [m for m, _ in b.search(q, 5)]


def test_open_set_threshold():
    ix, v = make("numpy")
    assert ix.identify(v[3], 0.9)[0] == "known"
    assert ix.identify(np.random.RandomState(5).randn(16), 0.99)[0] == "new"


def test_save_load(tmp_path):
    ix, v = make("numpy"); ix.save(str(tmp_path / "g.npz"))
    ix2 = EmbeddingIndex.load(str(tmp_path / "g.npz"))
    assert ix2.search(v[2], 1)[0][0] == "id2"
