"""Mean-variance portfolios with quadratic and with conic risk constraints (notebooks/WWW/SOC Portfolio.ipynb).

The mean vector and covariance matrix come from synthetic prices.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_soc.npz")
LIMIT = 15 / (252**0.5 * 100)


def solve():
    mean, cov = 100 * DATA["mu"], 1e4 * DATA["sigma"]  # percent
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(mean)), description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=mean)
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=cov)
    root = gp.Parameter(m, "root", domain=[i, j], records=np.linalg.cholesky(cov).T, description="square root of sigma")
    x = gp.Variable(m, "x", type="positive", domain=i)
    y = gp.Variable(m, "y", domain=i)
    risk = gp.Variable(m, "risk", type="positive", description="standard deviation")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    variance = gp.Sum([i, j], x[i] * sigma[i, j] * x[j])
    limit = gp.Equation(m, "limit")
    limit[...] = variance <= (100 * LIMIT) ** 2
    transform = gp.Equation(m, "transform", domain=i)
    transform[i] = y[i] == gp.Sum(j, root[i, j] * x[j])
    cone = gp.Equation(m, "cone")
    cone[...] = gp.math.sqr(risk) >= gp.Sum(i, gp.math.sqr(y[i]))
    cap = gp.Equation(m, "cap")
    cap[...] = risk <= 100 * LIMIT

    ret = gp.Sum(i, mu[i] * x[i])
    conic = [budget, transform, cone, cap]
    models = {
        "min_variance": (gp.Model(m, "m1", equations=[budget], problem="QCP", sense="min", objective=variance), 1e4),
        "max_return": (gp.Model(m, "m2", equations=[budget, limit], problem="QCP", sense="max", objective=ret), 100),
        "min_deviation": (gp.Model(m, "m3", equations=conic, problem="QCP", sense="min", objective=1 * risk), 100),
        "max_return_cone": (gp.Model(m, "m4", equations=conic, problem="QCP", sense="max", objective=ret), 100),
    }
    out = {}
    for name, (model, unit) in models.items():
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        out[name] = model.objective_value / unit
    return out


if __name__ == "__main__":
    print(solve())
