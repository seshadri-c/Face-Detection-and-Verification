"""ORL (AT&T) Database of Faces: 40 subjects x 10 images, 92x112 grayscale. Subject-disjoint splitting + pairs."""
import itertools
import os
import numpy as np
from PIL import Image


def load_orl(root):
    """Returns images uint8 (400,112,92) and subject labels (400,). Accepts root containing s1..s40."""
    imgs, ids = [], []
    for s in range(1, 41):
        for k in range(1, 11):
            p = os.path.join(root, f"s{s}", f"{k}.pgm")
            imgs.append(np.array(Image.open(p).convert("L")))
            ids.append(s - 1)
    return np.stack(imgs), np.array(ids)


def subject_split(seed, n_subjects=40, sizes=(28, 6, 6)):
    perm = np.random.RandomState(seed).permutation(n_subjects)
    a, b = sizes[0], sizes[0] + sizes[1]
    return perm[:a], perm[a:b], perm[b:]


def all_pairs(labels, idx):
    """Every unordered pair inside `idx`: returns (i, j, same)."""
    idx = np.asarray(idx)
    ii, jj = np.triu_indices(len(idx), 1)
    i, j = idx[ii], idx[jj]
    return i, j, (labels[i] == labels[j]).astype(np.int64)


def indices_of(labels, subjects):
    return np.where(np.isin(labels, subjects))[0]
