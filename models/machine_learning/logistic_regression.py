"""Logistic regression with L1 regularization (machine_learning/logistic_regression.ipynb).

The log-likelihood is a smooth concave NLP. Every eleventh of the 100 upstream weights is solved.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "ml_logistic.npz")
WEIGHTS = np.logspace(-2, 0, 100)[::11]


def solve():
    X = DATA["X"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(X.shape[0]), description="samples")
    j = gp.Set(m, "j", records=range(X.shape[1]), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=i, records=DATA["Y"])
    weight = gp.Parameter(m, "weight")

    plus = gp.Variable(m, "plus", type="positive", domain=j)
    minus = gp.Variable(m, "minus", type="positive", domain=j)
    score = gp.Variable(m, "score", domain=i)
    define = gp.Equation(m, "define", domain=i)
    define[i] = score[i] == gp.Sum(j, x[i, j] * (plus[j] - minus[j]))

    likelihood = gp.Sum(i, y[i] * score[i] - gp.math.log(1 + gp.math.exp(score[i]))) / gp.Card(i)
    model = gp.Model(
        m,
        "logistic",
        equations=[define],
        problem="NLP",
        sense="max",
        objective=likelihood - weight * gp.Sum(j, plus[j] + minus[j]),
    )
    out = {"objectives": [], "test_errors": []}
    for value in WEIGHTS:
        weight[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
        out["objectives"].append(model.objective_value)
        predicted = DATA["X_test"] @ (plus.toDense() - minus.toDense()) > 0
        out["test_errors"].append(float(np.mean(predicted != DATA["Y_test"])))
    return out


if __name__ == "__main__":
    print(solve())
