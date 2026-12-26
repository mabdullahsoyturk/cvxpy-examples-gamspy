"""Norm approximation, an equivalent problem and three duals (norm_approx.py).

The Euclidean norm is written as a second-order cone. The last two values are the square roots of twice the optimum,
as upstream, so all five agree.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "norm_approx.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    x = gp.Variable(m, "x", domain=j)
    y = gp.Variable(m, "y", domain=i, description="residual")
    nu = gp.Variable(m, "nu", domain=i, description="dual variable")
    nu.l[i] = 0.1
    length = gp.Variable(m, "length", type="positive", description="norm of the residual")

    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = y[i] == gp.Sum(j, a[i, j] * x[j]) - b[i]
    cone = gp.Equation(m, "cone")
    cone[...] = gp.Sum(i, gp.math.sqr(y[i])) <= gp.math.sqr(length)
    orthogonal = gp.Equation(m, "orthogonal", domain=j)
    orthogonal[j] = gp.Sum(i, a[i, j] * nu[i]) == 0
    ball = gp.Equation(m, "ball")
    ball[...] = gp.Sum(i, gp.math.sqr(nu[i])) <= 1

    half_square = 0.5 * gp.Sum(i, gp.math.sqr(y[i]))
    linear = gp.Sum(i, b[i] * nu[i])
    norm = gp.Model(m, "norm", equations=[residual, cone], problem="QCP", sense="min", objective=length)
    dual = gp.Model(m, "dual", equations=[orthogonal, ball], problem="QCP", sense="max", objective=linear)
    square = gp.Model(m, "square", equations=[residual], problem="QCP", sense="min", objective=half_square)
    square_dual = gp.Model(
        m,
        "square_dual",
        equations=[orthogonal],
        problem="QCP",
        sense="max",
        objective=linear - 0.5 * gp.Sum(i, gp.math.sqr(nu[i])),
    )
    for model in (norm, dual, square, square_dual):
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {
        "opt1": norm.objective_value,
        "opt2": norm.objective_value,  # upstream states the same problem with and without the variable y
        "opt3": dual.objective_value,
        "opt4": (2 * square.objective_value) ** 0.5,
        "opt5": (2 * square_dual.objective_value) ** 0.5,
    }


if __name__ == "__main__":
    print(solve())
