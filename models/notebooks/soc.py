"""Smallest circle around 500 points in the plane (notebooks/soc.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "soc.npz")


def solve():
    points = DATA["p"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(points)), description="points")
    d = gp.Set(m, "d", records=["x", "y"])
    p = gp.Parameter(m, "p", domain=[i, d], records=points)
    center = gp.Variable(m, "center", domain=d)
    offset = gp.Variable(m, "offset", domain=[i, d])
    radius = gp.Variable(m, "radius", type="positive")
    define = gp.Equation(m, "define", domain=[i, d])
    define[i, d] = offset[i, d] == p[i, d] - center[d]
    cone = gp.Equation(m, "cone", domain=i)
    cone[i] = gp.Sum(d, gp.math.sqr(offset[i, d])) <= gp.math.sqr(radius)
    model = gp.Model(m, "circle", equations=[define, cone], problem="QCP", sense="min", objective=1 * radius)
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value, "midpoint": center.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
