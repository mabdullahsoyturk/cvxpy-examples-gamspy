"""Least squares over binary vectors (extensions/integer_ls.py)."""

import gamspy as gp
import numpy as np

A = np.arange(1, 10).reshape(3, 3).T
Z = np.array([3, 7, 9])


def solve():
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(3)), gp.Set(m, "j", records=range(3))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    z = gp.Parameter(m, "z", domain=i, records=Z)
    x = gp.Variable(m, "x", type="binary", domain=j)
    fit = gp.Sum(i, gp.math.sqr(gp.Sum(j, a[i, j] * x[j]) - z[i]))
    model = gp.Model(m, "integer_ls", problem="MIQCP", sense="min", objective=fit)
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().round().astype(int).tolist()}


if __name__ == "__main__":
    print(solve())
