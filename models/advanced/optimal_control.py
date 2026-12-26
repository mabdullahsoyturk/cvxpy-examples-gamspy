"""Control of a linear system with quadratic input and L1 state cost (advanced/optimal_control.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "optimal_control.npz")
STAGES = 11


def solve():
    A, B = DATA["A"], DATA["B"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(STAGES + 1), description="stages, 0 is the initial state")
    i = gp.Set(m, "i", records=range(A.shape[0]), description="states")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=range(B.shape[1]), description="inputs")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=[i, k], records=B)
    start = gp.Parameter(m, "start", domain=i, records=DATA["x_init"])
    target = gp.Parameter(m, "target", domain=i, records=DATA["x_final"])
    x = gp.Variable(m, "x", domain=[t, i])
    u = gp.Variable(m, "u", domain=[t, k])
    size = gp.Variable(m, "size", type="positive", domain=[t, i], description="absolute value of x")
    later = gp.Ord(t) > 1
    x.fx[t, i].where[gp.Ord(t) == 1] = start[i]
    x.fx[t, i].where[gp.Ord(t) == gp.Card(t)] = target[i]
    dynamics = gp.Equation(m, "dynamics", domain=[t, i])
    dynamics[t, i].where[later] = x[t, i] == gp.Sum(j, a[i, j] * x[t.lag(1), j]) + gp.Sum(k, b[i, k] * u[t, k])
    above, below = gp.Equation(m, "above", domain=[t, i]), gp.Equation(m, "below", domain=[t, i])
    above[t, i].where[later] = size[t, i] >= x[t, i]
    below[t, i].where[later] = size[t, i] >= -x[t, i]
    cost = gp.Sum(t.where[later], gp.Sum(k, gp.math.sqr(u[t, k])) + gp.Sum(i, size[t, i]))
    model = gp.Model(m, "control", equations=m.getEquations(), problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
