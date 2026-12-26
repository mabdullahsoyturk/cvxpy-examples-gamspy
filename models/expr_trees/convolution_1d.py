"""Nonnegative deconvolution with a wide kernel (expr_trees/1D_convolution.py).

The signal has 100 samples instead of 1000, and the noise that is commented out upstream is added.
"""

from pathlib import Path

import numpy as np
from _deconvolution import fit

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "convolution_1d.npz")


def solve():
    return fit(DATA["kernel"], DATA["noisy"])


if __name__ == "__main__":
    print(solve())
