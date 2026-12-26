"""Consensus averaging of ten vectors with ADMM (admm_example.py).

The ten local problems are independent and solved as one model; 50 rounds as upstream.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "admm_example.npz")
RHO = 5
ROUNDS = 50


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=range(3), description="coordinates")
    k = gp.Set(m, "k", records=range(10), description="agents")
    a = gp.Parameter(m, "a", domain=[d, k], records=DATA["a"])
    u = gp.Parameter(m, "u", domain=[d, k], description="scaled dual variables")
    x_now = gp.Parameter(m, "x_now", domain=[d, k])
    z_now = gp.Parameter(m, "z_now", domain=d)
    x = gp.Variable(m, "x", domain=[d, k])
    z = gp.Variable(m, "z", domain=d)
    sqr = gp.math.sqr
    local = gp.Model(
        m,
        "local_step",
        problem="QCP",
        sense="min",
        objective=gp.Sum([d, k], sqr(x[d, k] - a[d, k]) + RHO / 2 * sqr(x[d, k] - z_now[d] + u[d, k])),
    )
    average = gp.Model(
        m,
        "average_step",
        problem="QCP",
        sense="min",
        objective=gp.Sum([d, k], RHO / 2 * sqr(x_now[d, k] - z[d] + u[d, k])),
    )
    for _ in range(ROUNDS):
        local.solve(solver="CONOPT")
        x_now[d, k] = x.l[d, k]
        average.solve(solver="CONOPT")
        assert local.status == average.status == gp.ModelStatus.OptimalLocal  # convex QPs
        z_now[d] = z.l[d]
        u[d, k] = u[d, k] + x_now[d, k] - z_now[d]
    return {"z": z_now.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
