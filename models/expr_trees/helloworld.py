"""Nonnegative deconvolution of a blurred signal (expr_trees/helloworld.py).

The signal has 200 samples instead of 1000.
"""

from pathlib import Path

import numpy as np
from _deconvolution import fit

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "helloworld.npz")


def solve():
    return fit(DATA["kernel"], DATA["noisy"])


if __name__ == "__main__":
    print(solve())
