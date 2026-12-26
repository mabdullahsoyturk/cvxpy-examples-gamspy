"""LP relaxation of a Boolean linear program and rounding with a threshold (notebooks/pa3p18.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "pa3p18.npz")


def solve():
    A, b, c = DATA["A"], DATA["b"], DATA["c"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    rhs = gp.Parameter(m, "rhs", domain=i, records=b)
    cost = gp.Parameter(m, "cost", domain=j, records=c)
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.up[j] = 1
    limit = gp.Equation(m, "limit", domain=i)
    limit[i] = gp.Sum(j, a[i, j] * x[j]) <= rhs[i]
    model = gp.Model(m, "relaxation", equations=[limit], problem="LP", sense="min", objective=gp.Sum(j, cost[j] * x[j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    relaxed = x.toDense()
    rounded = [(relaxed >= t).astype(float) for t in np.linspace(0, 1, 100)]
    upper = min(c @ z for z in rounded if np.all(A @ z <= b))
    return {"objective": model.objective_value, "lower_bound": model.objective_value, "upper_bound": float(upper)}


if __name__ == "__main__":
    print(solve())
