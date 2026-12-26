"""Method of multipliers for the smallest L1 norm on an affine set (notebooks/WWW/MM.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_mm.npz")
RHO = 1.0
ROUNDS = 10


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    dual = gp.Parameter(m, "dual", domain=i, description="multipliers of A x = b")
    plus, minus = gp.Variable(m, "plus", "positive", domain=j), gp.Variable(m, "minus", "positive", domain=j)
    r = gp.Variable(m, "r", domain=i, description="residual")
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * (plus[j] - minus[j])) - b[i]
    norm = gp.Sum(j, plus[j] + minus[j])
    augmented = norm + gp.Sum(i, dual[i] * r[i]) + RHO / 2 * gp.Sum(i, gp.math.sqr(r[i]))

    lagrangian = gp.Model(m, "lagrangian", equations=[residual], problem="QCP", sense="min", objective=augmented)
    values = []
    for _ in range(ROUNDS):
        lagrangian.solve(solver="CONOPT")
        assert lagrangian.status == gp.ModelStatus.OptimalLocal  # convex QP
        values.append(lagrangian.objective_value)
        dual[i] = dual[i] + RHO * r.l[i]

    r.fx[i] = 0
    primal = gp.Model(m, "primal", equations=[residual], problem="LP", sense="min", objective=norm)
    primal.solve()
    assert primal.status == gp.ModelStatus.OptimalGlobal
    return {"objective": primal.objective_value, "augmented_lagrangians": values}


if __name__ == "__main__":
    print(solve())
