"""Integer least squares (notebooks/WWW/mixed_integer_quadratic_program.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_mixed_integer_quadratic_program.npz")
BOUND = 100  # integer variables need finite bounds; far away from the solution


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", type="integer", domain=j)
    x.lo[j] = -BOUND
    x.up[j] = BOUND
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) - b[i]
    model = gp.Model(
        m, "miqp", equations=[residual], problem="MIQCP", sense="min", objective=gp.Sum(i, gp.math.sqr(r[i]))
    )
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().round().astype(int).tolist()}


if __name__ == "__main__":
    print(solve())
