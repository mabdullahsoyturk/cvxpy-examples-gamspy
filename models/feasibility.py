"""Feasibility check of a system of linear inequalities (feasibility.py).

Upstream compares a test with an arbitrary objective and one with a zero objective; the second one is used here.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "feasibility.npz")


def is_feasible(A, b):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    rhs = gp.Parameter(m, "rhs", domain=i, records=b)
    x = gp.Variable(m, "x", domain=j)
    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, a[i, j] * x[j]) >= rhs[i]
    model = gp.Model(m, "feasible", equations=[rows], problem="LP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    return model.status == gp.ModelStatus.OptimalGlobal


def solve():
    A, b = DATA["A"], DATA["b"]
    contradiction = np.vstack([A, -A[:1]]), np.append(b, 1 - b[0])  # a x >= b and a x <= b - 1
    return {"feasible": is_feasible(A, b), "feasible_with_contradiction": is_feasible(*contradiction)}


if __name__ == "__main__":
    print(solve())
