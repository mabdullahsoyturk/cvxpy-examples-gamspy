"""Least squares with binary variables: relaxation, rounding and the exact optimum (relax_and_round.py).

Sizes 1 to 12 instead of 1 to 35. The upstream branch and bound is replaced by a MIQCP solve.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "relax_and_round.npz")
SIZES = range(1, 13)


def example(n):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(2 * n))
    j = gp.Set(m, "j", records=range(n))
    a = gp.Parameter(m, "a", domain=[i, j], records=DATA[f"A{n}"])
    b = gp.Parameter(m, "b", domain=[i, j], records=DATA[f"B{n}"])
    c = gp.Parameter(m, "c", domain=i, records=DATA[f"c{n}"])
    x = gp.Variable(m, "x", domain=j)
    z = gp.Variable(m, "z", type="binary", domain=j)
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j] + b[i, j] * z[j]) - c[i]
    fit = gp.Sum(i, gp.math.sqr(r[i]))
    relaxed = gp.Model(m, "relaxed", equations=[residual], problem="RMIQCP", sense="min", objective=fit)
    exact = gp.Model(m, "exact", equations=[residual], problem="MIQCP", sense="min", objective=fit)

    relaxed.solve(solver="CONOPT")
    assert relaxed.status == gp.ModelStatus.OptimalLocal  # convex QP
    values = [relaxed.objective_value]
    z.fx[j] = gp.math.Round(z.l[j])
    relaxed.solve(solver="CONOPT")
    assert relaxed.status == gp.ModelStatus.OptimalLocal
    values.append(relaxed.objective_value)
    z.lo[j] = 0
    z.up[j] = 1
    exact.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert exact.status == gp.ModelStatus.OptimalGlobal
    return [*values, exact.objective_value]


def solve():
    relaxed, rounded, truth = zip(*(example(n) for n in SIZES))
    return {"relaxed": list(relaxed), "rounded": list(rounded), "truth": list(truth)}


if __name__ == "__main__":
    print(solve())
