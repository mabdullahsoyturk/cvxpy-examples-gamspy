"""Support vector classifier with L1 regularization along a grid of weights (machine_learning/svm.ipynb).

The hinge loss and the 1-norm are written with nonnegative variables, so every point of the path is an LP. Every
ninth of the 100 upstream weights is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ml_svm.npz")
WEIGHTS = np.logspace(-2, 0, 100)[::9]


def solve():
    X, Y = DATA["X"], DATA["Y"].ravel()
    samples, features = X.shape
    m = gp.Container()
    i = gp.Set(m, "i", records=range(samples), description="samples")
    j = gp.Set(m, "j", records=range(features), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=i, records=Y)
    weight = gp.Parameter(m, "weight")

    beta_pos = gp.Variable(m, "beta_pos", type="positive", domain=j)
    beta_neg = gp.Variable(m, "beta_neg", type="positive", domain=j)
    offset = gp.Variable(m, "offset")
    loss = gp.Variable(m, "loss", type="positive", domain=i, description="hinge loss")

    hinge = gp.Equation(m, "hinge", domain=i)
    hinge[i] = loss[i] >= 1 - y[i] * (gp.Sum(j, x[i, j] * (beta_pos[j] - beta_neg[j])) - offset)

    model = gp.Model(
        m,
        "svm",
        equations=[hinge],
        problem="LP",
        sense="min",
        objective=gp.Sum(i, loss[i]) / samples + weight * gp.Sum(j, beta_pos[j] + beta_neg[j]),
    )
    objectives, test_error = [], []
    for value in WEIGHTS:
        weight[...] = value
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        objectives.append(model.objective_value)
        beta = beta_pos.toDense() - beta_neg.toDense()
        truth = np.sign(DATA["X_test"] @ DATA["beta_true"].ravel())
        test_error.append(float(np.mean(truth != np.sign(DATA["X_test"] @ beta - offset.toValue()))))
    return {"objectives": objectives, "test_error": test_error}


if __name__ == "__main__":
    print(solve())
