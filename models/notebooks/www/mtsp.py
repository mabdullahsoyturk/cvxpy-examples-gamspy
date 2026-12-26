"""Traveling salesman problem with one and with three salesmen (notebooks/WWW/mTSP_en.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_mtsp.npz")


def shortest_tours(distances, salesmen):
    size = len(distances)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(size), description="points, the first one is the depot")
    j = gp.Alias(m, "j", i)
    distance = gp.Parameter(m, "distance", domain=[i, j], records=distances)
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if j follows i")
    x.fx[i, i] = 0
    u = gp.Variable(m, "u", domain=i, description="position in the tour")
    u.lo[i] = 2
    u.up[i] = size
    visits = gp.Parameter(m, "visits", domain=i)
    visits[i] = 1 + (salesmen - 1) * (gp.Ord(i) == 1)
    leave, enter = gp.Equation(m, "leave", domain=i), gp.Equation(m, "enter", domain=j)
    leave[i] = gp.Sum(j, x[i, j]) == visits[i]
    enter[j] = gp.Sum(i, x[i, j]) == visits[j]
    order = gp.Equation(m, "order", domain=[i, j])
    order[i, j].where[(gp.Ord(i) > 1) & (gp.Ord(j) > 1) & (gp.Ord(i) != gp.Ord(j))] = u[i] - u[j] + 1 <= (size - 1) * (
        1 - x[i, j]
    )
    length = gp.Sum([i, j], distance[i, j] * x[i, j])
    model = gp.Model(m, "tours", equations=m.getEquations(), problem="MIP", sense="min", objective=length)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {"one_salesman": shortest_tours(DATA["C"], 1), "three_salesmen": shortest_tours(DATA["C"], 3)}


if __name__ == "__main__":
    print(solve())
