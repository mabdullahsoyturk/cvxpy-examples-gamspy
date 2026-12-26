"""L1 trend filtering of a time series (notebooks/WWW/l1_trend_filter.ipynb).

A synthetic series of 400 points replaces the index levels used upstream.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_l1_trend_filter.npz")
WEIGHT = 50


def solve():
    Y = DATA["y"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(len(Y)))
    y = gp.Parameter(m, "y", domain=t, records=Y)
    x = gp.Variable(m, "x", domain=t)
    x.l[t] = y[t]
    plus, minus = gp.Variable(m, "plus", "positive", domain=t), gp.Variable(m, "minus", "positive", domain=t)
    inner = (gp.Ord(t) > 1) & (gp.Ord(t) < gp.Card(t))
    curvature = gp.Equation(m, "curvature", domain=t)
    curvature[t].where[inner] = plus[t] - minus[t] == x[t.lag(1)] - 2 * x[t] + x[t.lead(1)]
    cost = 0.5 * gp.Sum(t, gp.math.sqr(y[t] - x[t])) + WEIGHT * gp.Sum(t.where[inner], plus[t] + minus[t])
    model = gp.Model(m, "trend", equations=[curvature], problem="QCP", sense="min", objective=cost)
    model.solve(solver="CPLEX", solver_options={"barepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
