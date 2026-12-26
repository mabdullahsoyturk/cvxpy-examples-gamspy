"""Monotone outputs of a log-linear model and a least squares fit (notebooks/derivatives/structured_prediction.ipynb).

40 inputs drawn with NumPy replace 100 drawn with PyTorch. The gradient training of the notebook is not translated.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "structured_prediction.npz")


def solve():
    A, c, inputs = DATA["A"], DATA["c"], DATA["inputs"]
    m = gp.Container()
    k = gp.Set(m, "k", records=range(len(inputs)), description="samples")
    j = gp.Set(m, "j", records=range(A.shape[1]), description="inputs")
    i = gp.Set(m, "i", records=range(A.shape[0]), description="outputs")
    logs = gp.Parameter(m, "logs", domain=[k, j], records=np.log(inputs))
    exponent = gp.Parameter(m, "exponent", domain=[i, j], records=A)
    log_c = gp.Parameter(m, "log_c", domain=i, records=np.log(c))
    prediction = gp.Parameter(m, "prediction", domain=[k, i])
    prediction[k, i] = log_c[i] + gp.Sum(j, exponent[i, j] * logs[k, j])

    y = gp.Variable(m, "y", domain=[k, i], description="logarithm of the output")
    increasing = gp.Equation(m, "increasing", domain=[k, i])
    increasing[k, i].where[gp.Ord(i) < gp.Card(i)] = y[k, i] <= y[k, i.lead(1)]
    gap = prediction[k, i] - y[k, i]
    outputs = gp.Model(
        m,
        "outputs",
        equations=[increasing],
        problem="NLP",
        sense="min",
        objective=gp.Sum([k, i], gp.math.exp(gap) + gp.math.exp(-gap)),
    )
    outputs.solve(solver="CONOPT")
    assert outputs.status == gp.ModelStatus.OptimalLocal  # convex

    theta, offset = gp.Variable(m, "theta", domain=[i, j]), gp.Variable(m, "offset", domain=i)
    residual = offset[i] + gp.Sum(j, theta[i, j] * logs[k, j]) - y.l[k, i]
    fit = gp.Model(m, "fit", problem="QCP", sense="min", objective=gp.Sum([k, i], gp.math.sqr(residual)) / gp.Card(k))
    fit.solve(solver="CONOPT")
    assert fit.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": outputs.objective_value, "least_squares": fit.objective_value}


if __name__ == "__main__":
    print(solve())
