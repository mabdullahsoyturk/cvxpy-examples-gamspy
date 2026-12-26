"""Long-only portfolio with a sparse factor model (expr_trees/portfolio_profiler.py).

500 assets and 20 factors instead of 10000 and 100.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "portfolio_profiler.npz")


def solve():
    F = DATA["F"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(F.shape[1]), description="assets")
    k = gp.Set(m, "k", records=range(F.shape[0]), description="factors")
    h = gp.Alias(m, "h", k)
    ret = gp.Parameter(m, "ret", domain=i, records=DATA["pbar"].ravel())
    loading = gp.Parameter(m, "loading", domain=[k, i], records=F)
    own = gp.Parameter(m, "own", domain=i, records=DATA["d"], description="idiosyncratic deviation")
    cov = gp.Parameter(m, "cov", domain=[k, h], records=DATA["Z"], description="factor covariance")
    x = gp.Variable(m, "x", type="positive", domain=i)
    f = gp.Variable(m, "f", domain=k, description="factor exposure")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    exposure = gp.Equation(m, "exposure", domain=k)
    exposure[k] = f[k] == gp.Sum(i, loading[k, i] * x[i])
    risk = gp.Sum(i, gp.math.sqr(own[i] * x[i])) + gp.Sum([k, h], f[k] * cov[k, h] * f[h])
    model = gp.Model(
        m,
        "portfolio",
        equations=[budget, exposure],
        problem="QCP",
        sense="min",
        objective=risk - gp.Sum(i, ret[i] * x[i]),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
