"""Placement of twelve guards along a parade route (notebooks/WWW/parade_route.ipynb).

Upstream reweights the relaxation twice to make it sparse. Only the first optimum is unique and compared.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_parade_route.npz")
GUARDS = 12
TAU = 1e-2


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]), description="points of the route")
    j = gp.Set(m, "j", records=range(A.shape[1]), description="possible guard positions")
    cover = gp.Parameter(m, "cover", domain=[i, j], records=A)
    weight = gp.Parameter(m, "weight", domain=j)
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.up[j] = 1
    worst = gp.Variable(m, "worst")
    protect, count = gp.Equation(m, "protect", domain=i), gp.Equation(m, "count")
    protect[i] = worst <= gp.Sum(j, cover[i, j] * x[j])
    count[...] = gp.Sum(j, x[j]) == GUARDS
    model = gp.Model(
        m,
        "parade",
        equations=[protect, count],
        problem="LP",
        sense="max",
        objective=worst - gp.Sum(j, weight[j] * x[j]),
    )
    values = []
    for _ in range(3):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        values.append(model.objective_value)
        weight[j] = 2 / (TAU + x.l[j])
    return {"first_round": values[0], "chosen": np.flatnonzero(x.toDense() > 0.5).tolist()}


if __name__ == "__main__":
    print(solve())
