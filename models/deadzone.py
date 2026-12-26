"""Regression with a deadzone penalty, ignoring residuals up to 1 (deadzone.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "deadzone.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", domain=j)
    excess = gp.Variable(m, "excess", type="positive", domain=i, description="residual beyond the deadzone")
    above, below = gp.Equation(m, "above", domain=i), gp.Equation(m, "below", domain=i)
    residual = gp.Sum(j, a[i, j] * x[j]) - b[i]
    above[i] = excess[i] >= residual - 1
    below[i] = excess[i] >= -residual - 1
    model = gp.Model(m, "deadzone", equations=[above, below], problem="LP", sense="min", objective=gp.Sum(i, excess[i]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
