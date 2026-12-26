"""Lasso regression along a grid of weights (machine_learning/lasso_regression.ipynb and .py).

Every seventh of the 50 upstream weights is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ml_lasso_regression.npz")
WEIGHTS = np.logspace(-2, 3, 50)[::7]


def solve():
    X, Y = DATA["X"], DATA["Y"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(X.shape[0]), description="training samples")
    j = gp.Set(m, "j", records=range(X.shape[1]), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=i, records=Y)
    weight = gp.Parameter(m, "weight")

    beta = gp.Variable(m, "beta", domain=j)
    r = gp.Variable(m, "r", domain=i, description="residual")
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, x[i, j] * beta[j]) - y[i]
    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    split = gp.Equation(m, "split", domain=j)
    split[j] = beta[j] == plus[j] - minus[j]

    penalty = gp.Sum(j, plus[j] + minus[j])
    model = gp.Model(
        m,
        "lasso",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=gp.Sum(i, gp.math.sqr(r[i])) + weight * penalty,
    )
    out = {"objectives": [], "train_errors": [], "test_errors": []}
    for value in WEIGHTS:
        weight[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
        fitted = beta.toDense()
        out["objectives"].append(model.objective_value)
        out["train_errors"].append(float(np.mean((X @ fitted - Y) ** 2)))
        out["test_errors"].append(float(np.mean((DATA["X_test"] @ fitted - DATA["Y_test"]) ** 2)))
    return out


if __name__ == "__main__":
    print(solve())
