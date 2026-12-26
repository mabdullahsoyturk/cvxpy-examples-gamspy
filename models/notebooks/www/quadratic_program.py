"""Quadratic program with equality and inequality constraints (notebooks/WWW/quadratic_program.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_quadratic_program.npz")


def solve():
    m = gp.Container()
    i, k = gp.Set(m, "i", records=range(15)), gp.Set(m, "k", records=range(5))
    j = gp.Set(m, "j", records=range(10))
    jj = gp.Alias(m, "jj", j)
    p = gp.Parameter(m, "p", domain=[j, jj], records=DATA["P"])
    q = gp.Parameter(m, "q", domain=j, records=DATA["q"])
    g = gp.Parameter(m, "g", domain=[i, j], records=DATA["G"])
    h = gp.Parameter(m, "h", domain=i, records=DATA["h"])
    a = gp.Parameter(m, "a", domain=[k, j], records=DATA["A"])
    b = gp.Parameter(m, "b", domain=k, records=DATA["b"])
    x = gp.Variable(m, "x", domain=j)
    inequality, equality = gp.Equation(m, "inequality", domain=i), gp.Equation(m, "equality", domain=k)
    inequality[i] = gp.Sum(j, g[i, j] * x[j]) <= h[i]
    equality[k] = gp.Sum(j, a[k, j] * x[j]) == b[k]
    cost = 0.5 * gp.Sum([j, jj], x[j] * p[j, jj] * x[jj]) + gp.Sum(j, q[j] * x[j])
    model = gp.Model(m, "qp", equations=[inequality, equality], problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
