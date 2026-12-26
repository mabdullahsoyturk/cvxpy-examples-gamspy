"""Quadratic program in a box, exercise 4.3 of Boyd and Vandenberghe (ex_4_3.py)."""

import gamspy as gp
import numpy as np

P = np.array([[13, 12, -2], [12, 17, 6], [-2, 6, 12]])
Q = np.array([-22, -14.5, 13])


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3))
    j = gp.Alias(m, "j", i)
    p = gp.Parameter(m, "p", domain=[i, j], records=P)
    q = gp.Parameter(m, "q", domain=i, records=Q)
    x = gp.Variable(m, "x", domain=i)
    x.lo[i] = -1
    x.up[i] = 1
    cost = 0.5 * gp.Sum([i, j], x[i] * p[i, j] * x[j]) + gp.Sum(i, q[i] * x[i]) + 1
    model = gp.Model(m, "box_qp", problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
