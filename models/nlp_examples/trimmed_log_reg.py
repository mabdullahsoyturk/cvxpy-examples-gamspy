"""Logistic regression with flipped labels and a trimmed loss (nlp_examples/trimmed_log_reg.py).

Synthetic data with 200 samples and 8 features replaces MNIST. The trimmed problem chooses the weights of the samples
together with the coefficients; it is nonconvex and solved locally from the fit to the flipped labels.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_trimmed_log_reg.npz")
FLIPPED = 6
KEEP = 0.95


def solve():
    X, label = DATA["X"], DATA["y"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(X.shape[0]), description="samples")
    j = gp.Set(m, "j", records=range(X.shape[1]), description="intercept and features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=i, records=label)
    theta = gp.Variable(m, "theta", domain=j)
    loss = gp.Variable(m, "loss", type="positive", domain=i)
    weight = gp.Variable(m, "weight", type="positive", domain=i)
    weight.up[i] = 1
    weight.l[i] = KEEP
    define = gp.Equation(m, "define", domain=i)
    define[i] = loss[i] >= gp.math.log(1 + gp.math.exp(-y[i] * gp.Sum(j, x[i, j] * theta[j])))
    keep = gp.Equation(m, "keep")
    keep[...] = gp.Sum(i, weight[i]) == KEEP * gp.Card(i)
    fit = gp.Model(m, "fit", equations=[define], problem="NLP", sense="min", objective=gp.Sum(i, loss[i]))
    trim = gp.Model(
        m, "trim", equations=[define, keep], problem="NLP", sense="min", objective=gp.Sum(i, weight[i] * loss[i])
    )

    def optimum(model):
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        return model.objective_value

    clean = optimum(fit)
    attacked_label = label.astype(float)
    attacked_label[np.argsort(X @ theta.toDense())[-FLIPPED:]] *= -1
    y.setRecords(attacked_label)
    return {"clean": clean, "attacked": optimum(fit), "trimmed": optimum(trim)}


if __name__ == "__main__":
    print(solve())
