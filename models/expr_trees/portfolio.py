"""Long-only portfolio with a dense covariance matrix (expr_trees/portfolio.py). 200 assets instead of 8000."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "expr_portfolio.npz")


def solve():
    S = DATA["S"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(S)), description="assets")
    j = gp.Alias(m, "j", i)
    ret = gp.Parameter(m, "ret", domain=i, records=DATA["pbar"].ravel())
    cov = gp.Parameter(m, "cov", domain=[i, j], records=S)
    x = gp.Variable(m, "x", type="positive", domain=i)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    cost = gp.Sum([i, j], x[i] * cov[i, j] * x[j]) - gp.Sum(i, ret[i] * x[i])
    model = gp.Model(m, "portfolio", equations=[budget], problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
