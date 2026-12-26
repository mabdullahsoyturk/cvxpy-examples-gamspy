"""Optimal power flow in a network with nine buses (nlp_examples/power_flow.ipynb).

The problem has several local optima; the best of a few random starts is returned.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_power_flow.npz")
GENERATORS = {  # smallest and largest real power, coefficients of the cost
    0: (10, 250, 0.11, 5, 150),
    1: (10, 300, 0.085, 1.2, 600),
    2: (10, 270, 0.1225, 1, 335),
}
STARTS = 12
LOADS = {4: (54, 18), 6: (60, 21), 8: (75, 30)}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(9), description="buses")
    j = gp.Alias(m, "j", i)
    g = gp.Set(m, "g", domain=i, records=list(GENERATORS), description="generators")
    conductance = gp.Parameter(m, "conductance", domain=[i, j], records=DATA["G"])
    susceptance = gp.Parameter(m, "susceptance", domain=[i, j], records=DATA["B"])
    line = gp.Set(m, "line", domain=[i, j], description="connected buses")
    line[i, j] = susceptance[i, j] != 0
    k = gp.Set(m, "k", records=["quadratic", "linear", "fixed"])
    cost = gp.Parameter(
        m,
        "cost",
        domain=[g, k],
        records=[(b, c, v) for b, row in GENERATORS.items() for c, v in zip(k.toList(), row[2:])],
    )
    v = gp.Variable(m, "v", domain=i, description="voltage")
    v.lo[i] = 0.9
    v.up[i] = 1.1
    v.l[i] = 1
    theta = gp.Variable(m, "theta", domain=i, description="angle")
    theta.fx["0"] = 0
    p, q = gp.Variable(m, "p", domain=i), gp.Variable(m, "q", domain=i)
    p.fx[i] = 0
    q.fx[i] = 0
    for bus, (low, high, *_) in GENERATORS.items():
        p.lo[str(bus)] = low
        p.up[str(bus)] = high
        q.lo[str(bus)] = -5
    for bus, (real, reactive) in LOADS.items():
        p.fx[str(bus)] = -real
        q.fx[str(bus)] = -reactive

    cos, sin = gp.math.cos(theta[i] - theta[j]), gp.math.sin(theta[i] - theta[j])
    real_balance = gp.Equation(m, "real_balance", domain=i)
    real_balance[i] = p[i] == v[i] * gp.Sum(line[i, j], v[j] * (conductance[i, j] * cos + susceptance[i, j] * sin))
    reactive_balance = gp.Equation(m, "reactive_balance", domain=i)
    reactive_balance[i] = q[i] == v[i] * gp.Sum(line[i, j], v[j] * (conductance[i, j] * sin - susceptance[i, j] * cos))
    total = gp.Sum(g, cost[g, "quadratic"] * gp.math.sqr(p[g]) + cost[g, "linear"] * p[g] + cost[g, "fixed"])
    model = gp.Model(
        m, "power_flow", equations=[real_balance, reactive_balance], problem="NLP", sense="min", objective=total
    )
    best = {"objective": float("inf")}
    for _ in range(STARTS):
        model.solve(solver="CONOPT")
        if model.status == gp.ModelStatus.OptimalLocal and model.objective_value < best["objective"]:
            best = {"objective": model.objective_value, "p": p.toDict()}
        v.l[i] = gp.math.uniform(0.9, 1.1)
        theta.l[i].where[gp.Ord(i) > 1] = gp.math.uniform(-0.5, 0.5)
    return best


if __name__ == "__main__":
    print(solve())
