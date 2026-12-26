"""Shortest vector with a small least squares error (notebooks/dqcp/minimum_length_least_squares.ipynb).

The length is the position of the last nonzero entry. As in upstream it is found by bisection.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "minimum_length_least_squares.npz")
TOLERANCE = 1e-2


def solve():
    A, b = DATA["A"], DATA["b"]
    n = A.shape[1]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(n))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    rhs = gp.Parameter(m, "rhs", domain=i, records=b)
    length = gp.Parameter(m, "length")
    x = gp.Variable(m, "x", domain=j)
    error = gp.Sum(j.where[gp.Ord(j) <= length], a[i, j] * x[j]) - rhs[i]
    model = gp.Model(m, "fit", problem="QCP", sense="min", objective=gp.Sum(i, gp.math.sqr(error)) / gp.Card(i))
    low, high = 0, n  # an error below the tolerance is impossible with low and possible with high entries
    while high - low > 1:
        middle = (low + high) // 2
        length[...] = middle
        model.solve(solver="CPLEX")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        low, high = (low, middle) if model.objective_value <= TOLERANCE else (middle, high)
    return {"objective": high}


if __name__ == "__main__":
    print(solve())
