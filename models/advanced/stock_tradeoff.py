"""Risk-return trade-off with a factor covariance (advanced/stock_tradeoff.py).

Every eleventh of the 100 upstream risk aversion values is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "stock_tradeoff.npz")


def solve():
    F = DATA["F"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(F.shape[0]), description="assets")
    k = gp.Set(m, "k", records=range(F.shape[1]), description="factors")
    mu = gp.Parameter(m, "mu", domain=i, records=DATA["mu"])
    loading = gp.Parameter(m, "loading", domain=[i, k], records=F)
    own = gp.Parameter(m, "own", domain=i, records=DATA["d"], description="idiosyncratic deviation")
    gamma = gp.Parameter(m, "gamma")
    x = gp.Variable(m, "x", type="positive", domain=i)
    f = gp.Variable(m, "f", domain=k, description="factor exposure")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    exposure = gp.Equation(m, "exposure", domain=k)
    exposure[k] = f[k] == gp.Sum(i, loading[i, k] * x[i])
    variance = gp.Sum(k, gp.math.sqr(f[k])) + gp.Sum(i, gp.math.sqr(own[i] * x[i]))
    model = gp.Model(
        m,
        "tradeoff",
        equations=[budget, exposure],
        problem="QCP",
        sense="max",
        objective=gp.Sum(i, mu[i] * x[i]) - gamma * variance,
    )
    objectives = []
    for value in np.logspace(-1, 2, num=100)[::11]:
        gamma[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
