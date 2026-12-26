"""Support vector machine trained by consensus ADMM, 1000 samples and ten rounds (admm_svm_pool.py)."""

from pathlib import Path

import numpy as np
from _svm_admm import consensus

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "admm_svm_pool.npz")


def solve():
    return consensus(DATA["sample"], DATA["label"], splits=4, gamma=1.0, rounds=10)


if __name__ == "__main__":
    print(solve())
