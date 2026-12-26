"""Support vector machine trained by consensus ADMM (admm_svm_procs.py).

2000 samples, 20 rounds and a hinge weight of 0.1.
"""

from pathlib import Path

import numpy as np
from _svm_admm import consensus

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "admm_svm_procs.npz")


def solve():
    return consensus(DATA["sample"], DATA["label"], splits=4, gamma=0.1, rounds=20)


if __name__ == "__main__":
    print(solve())
