"""Shortest open path through ten random points (extensions/tsp.py).

Upstream runs an ADMM heuristic on an assignment matrix. The path is modelled here as a tour through an additional
city at distance zero from all others.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "extensions_tsp.npz")


def solve():
    xy = DATA["xy"]
    size = len(xy)
    m = gp.Container()
    i = gp.Set(m, "i", records=["start", *range(size)], description="cities and the artificial start")
    j = gp.Alias(m, "j", i)
    city = gp.Set(m, "city", domain=i, records=range(size))
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    distance = gp.Parameter(
        m, "distance", domain=[i, j], records=[(a, b, gaps[a, b]) for a in range(size) for b in range(size) if a != b]
    )
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if j follows i")
    x.fx[i, i] = 0
    u = gp.Variable(m, "u", type="positive", domain=i, description="position in the path")
    u.up[i] = size - 1
    leave, enter = gp.Equation(m, "leave", domain=i), gp.Equation(m, "enter", domain=j)
    leave[i] = gp.Sum(j, x[i, j]) == 1
    enter[j] = gp.Sum(i, x[i, j]) == 1
    order = gp.Equation(m, "order", domain=[i, j])
    order[i, j].where[city[i] & city[j] & (gp.Ord(i) != gp.Ord(j))] = u[i] - u[j] + size * x[i, j] <= size - 1
    length = gp.Sum([i, j], distance[i, j] * x[i, j])
    model = gp.Model(m, "path", equations=m.getEquations(), problem="MIP", sense="min", objective=length)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
