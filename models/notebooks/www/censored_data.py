"""Regression with censored observations (notebooks/WWW/censored_data.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_censored_data.npz")


def solve():
    X, Y = DATA["X"], DATA["y"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(X)), description="observations")
    seen = gp.Set(m, "seen", domain=i, records=range(len(Y)), description="uncensored observations")
    j = gp.Set(m, "j", records=range(X.shape[1]), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=X)
    y = gp.Parameter(m, "y", domain=seen, records=Y)
    c = gp.Variable(m, "c", domain=j)
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[seen] = r[seen] == gp.Sum(j, x[seen, j] * c[j]) - y[seen]
    censored = gp.Equation(m, "censored", domain=i)
    censored[i].where[~seen[i]] = gp.Sum(j, x[i, j] * c[j]) >= float(DATA["D"])
    model = gp.Model(
        m,
        "censored_fit",
        equations=[residual, censored],
        problem="QCP",
        sense="min",
        objective=gp.Sum(seen, gp.math.sqr(r[seen])),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value, "c": c.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
