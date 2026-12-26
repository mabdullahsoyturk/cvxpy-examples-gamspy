"""Symmetric traveling salesman problem with position variables (tsp_mip.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "tsp_mip.npz")


def solve():
    distances = DATA["distances"]
    size = len(distances)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(size), description="cities")
    j = gp.Alias(m, "j", i)
    distance = gp.Parameter(m, "distance", domain=[i, j], records=distances)
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if j follows i")
    x.fx[i, i] = 0
    u = gp.Variable(m, "u", domain=i, description="position in the tour")
    leave, enter = gp.Equation(m, "leave", domain=i), gp.Equation(m, "enter", domain=j)
    leave[i] = gp.Sum(j, x[i, j]) == 1
    enter[j] = gp.Sum(i, x[i, j]) == 1
    order = gp.Equation(m, "order", domain=[i, j])
    order[i, j].where[(gp.Ord(i) > 1) & (gp.Ord(j) > 1) & (gp.Ord(i) != gp.Ord(j))] = (
        u[i] - u[j] + size * x[i, j] <= size - 1
    )
    length = gp.Sum([i, j], distance[i, j] * x[i, j])
    model = gp.Model(m, "tsp", equations=m.getEquations(), problem="MIP", sense="min", objective=length)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "arcs": [k for k, v in x.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
