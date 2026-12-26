"""Lasso along a grid of weights (lasso.py). Every ninth of the 100 upstream weights is solved."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "lasso.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    gamma = gp.Parameter(m, "gamma")
    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * (plus[j] - minus[j])) - b[i]
    cost = gp.Sum(i, gp.math.sqr(r[i])) + gamma * gp.Sum(j, plus[j] + minus[j])
    model = gp.Model(m, "lasso", equations=[residual], problem="QCP", sense="min", objective=cost)
    objectives, path = [], []
    for value in np.logspace(-1, 2, num=100)[::9]:
        gamma[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
        objectives.append(model.objective_value)
        path.append((plus.toDense() - minus.toDense()).tolist())
    return {"objectives": objectives, "x": path}


if __name__ == "__main__":
    print(solve())
