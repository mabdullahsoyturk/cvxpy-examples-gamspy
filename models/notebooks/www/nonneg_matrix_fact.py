"""Nonnegative matrix factorization by alternating least squares (notebooks/WWW/nonneg_matrix_fact.ipynb).

The first X has a zero row, so the following Y is not unique and later residuals depend on the solver.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_nonneg_matrix_fact.npz")
ROUNDS = 30


def solve():
    A, start = DATA["A"], DATA["Y"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    k = gp.Set(m, "k", records=range(start.shape[1]), description="rank")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    y_now = gp.Parameter(m, "y_now", domain=[i, k], records=start)
    x_now = gp.Parameter(m, "x_now", domain=[k, j])
    x = gp.Variable(m, "x", type="positive", domain=[k, j])
    y = gp.Variable(m, "y", type="positive", domain=[i, k])
    r = gp.Variable(m, "r", domain=[i, j])
    fit_x, fit_y = gp.Equation(m, "fit_x", domain=[i, j]), gp.Equation(m, "fit_y", domain=[i, j])
    fit_x[i, j] = r[i, j] == a[i, j] - gp.Sum(k, y_now[i, k] * x[k, j])
    fit_y[i, j] = r[i, j] == a[i, j] - gp.Sum(k, y[i, k] * x_now[k, j])
    cost = gp.Sum([i, j], gp.math.sqr(r[i, j]))
    step_x = gp.Model(m, "step_x", equations=[fit_x], problem="QCP", sense="min", objective=cost)
    step_y = gp.Model(m, "step_y", equations=[fit_y], problem="QCP", sense="min", objective=cost)

    residuals = []
    for iteration in range(ROUNDS):
        model = step_y if iteration % 2 else step_x
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
        if iteration % 2:
            y_now[i, k] = y.l[i, k]
        else:
            x_now[k, j] = x.l[k, j]
        residuals.append(model.objective_value**0.5)
    return {"first_residuals": residuals[:2], "residuals": residuals}


if __name__ == "__main__":
    print(solve())
