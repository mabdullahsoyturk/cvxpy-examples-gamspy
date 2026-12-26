"""Convex quadratic program with three quadratic constraints (qcqp.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "qcqp.npz")


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=range(4), description="quadratic functions, 0 is the objective")
    i = gp.Set(m, "i", records=range(6))
    j = gp.Alias(m, "j", i)
    p = gp.Parameter(m, "p", domain=[k, i, j], records=DATA["P"])
    q = gp.Parameter(m, "q", domain=[k, i], records=DATA["q"].reshape(4, 6))
    r = gp.Parameter(m, "r", domain=k, records=DATA["r"].ravel())
    x = gp.Variable(m, "x", domain=i)
    value = gp.Variable(m, "value", domain=k)
    value.up[k].where[gp.Ord(k) > 1] = 0
    define = gp.Equation(m, "define", domain=k)
    define[k] = value[k] >= 0.5 * gp.Sum([i, j], x[i] * p[k, i, j] * x[j]) + gp.Sum(i, q[k, i] * x[i]) + r[k]
    model = gp.Model(m, "qcqp", equations=[define], problem="QCP", sense="min", objective=1 * value["0"])
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
