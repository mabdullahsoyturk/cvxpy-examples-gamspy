"""Portfolios of least risk with limits on short positions, and their frontiers (notebooks/pa13p3.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "pa13p3.npz")
WEIGHTS = np.logspace(0, 5, 20)
SHORT = 0.5


def solve():
    mean, cov = DATA["pbar"].ravel(), DATA["S"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(mean)), description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=mean)
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=cov)
    weight = gp.Parameter(m, "weight", description="aversion to risk")
    long, short = gp.Variable(m, "long", "positive", domain=i), gp.Variable(m, "short", "positive", domain=i)
    allowed = gp.Parameter(m, "allowed", description="largest total short position")
    x = long[i] - short[i]
    budget, limit, target = gp.Equation(m, "budget"), gp.Equation(m, "limit"), gp.Equation(m, "target")
    budget[...] = gp.Sum(i, x) == 1
    limit[...] = gp.Sum(i, short[i]) <= allowed
    target[...] = gp.Sum(i, mu[i] * x) == gp.Sum(i, mu[i]) / gp.Card(i)
    risk = gp.Sum([i, j], (long[i] - short[i]) * sigma[i, j] * (long[j] - short[j]))
    least = gp.Model(m, "least", equations=[budget, limit, target], problem="QCP", sense="min", objective=risk)
    tradeoff = gp.Model(
        m,
        "tradeoff",
        equations=[budget, limit],
        problem="QCP",
        sense="min",
        objective=weight * risk - gp.Sum(i, mu[i] * x),
    )

    def optimum(model, short_limit):
        allowed[...] = short_limit
        model.solve(solver="CPLEX", solver_options={"barepcomp": 1e-12})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        return model.objective_value

    risks = [optimum(least, short_limit) for short_limit in (1000, 0, SHORT)]
    frontiers = {0: [], SHORT: []}
    for value in WEIGHTS:
        weight[...] = value
        for short_limit, values in frontiers.items():
            values.append(optimum(tradeoff, short_limit))
    return {
        "objective": risks[0],
        "risk_unconstrained": risks[0],
        "risk_long_only": risks[1],
        "risk_short_limit": risks[2],
        "long_only": frontiers[0],
        "short_limit": frontiers[SHORT],
    }


if __name__ == "__main__":
    print(solve())
