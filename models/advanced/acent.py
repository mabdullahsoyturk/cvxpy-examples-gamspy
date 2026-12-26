"""Analytic center of an affine set in the positive orthant (advanced/acent.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "acent.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.lo[j] = 1e-6
    x.l[j] = 1
    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    model = gp.Model(m, "center", equations=[rows], problem="NLP", sense="min", objective=-gp.Sum(j, gp.math.log(x[j])))
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
