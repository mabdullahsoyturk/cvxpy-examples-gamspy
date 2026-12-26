"""Linear program with inequality constraints (notebooks/WWW/linear_program.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_linear_program.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    c = gp.Parameter(m, "c", domain=j, records=DATA["c"])
    x = gp.Variable(m, "x", domain=j)
    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    model = gp.Model(m, "lp", equations=[rows], problem="LP", sense="min", objective=gp.Sum(j, c[j] * x[j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
