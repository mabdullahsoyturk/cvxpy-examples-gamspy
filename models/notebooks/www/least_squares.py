"""Least squares (notebooks/WWW/least_squares.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_least_squares.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", domain=j)
    cost = gp.Sum(i, gp.math.sqr(gp.Sum(j, a[i, j] * x[j]) - b[i]))
    model = gp.Model(m, "least_squares", problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
