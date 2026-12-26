"""Comparison of the L1, L2 and deadzone penalties (penalty_comp_cvx.py).

As upstream, the deadzone problem uses the residual A x + b and the other two A x - b, which gives the same optimum.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "penalty_comp.npz")
DEADZONE = 0.5


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    sign = gp.Parameter(m, "sign", description="sign of b in the residual")
    zone = gp.Parameter(m, "zone", description="half width of the penalty-free zone")
    x = gp.Variable(m, "x", domain=j)
    r = gp.Variable(m, "r", domain=i)
    penalty = gp.Variable(m, "penalty", type="positive", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) + sign * b[i]
    above, below = gp.Equation(m, "above", domain=i), gp.Equation(m, "below", domain=i)
    above[i] = penalty[i] >= r[i] - zone
    below[i] = penalty[i] >= -r[i] - zone
    piecewise = gp.Model(
        m, "piecewise", equations=[residual, above, below], problem="LP", sense="min", objective=gp.Sum(i, penalty[i])
    )
    squares = gp.Model(
        m, "squares", equations=[residual], problem="QCP", sense="min", objective=gp.Sum(i, gp.math.sqr(r[i]))
    )

    def value(model, sign_value, zone_value):
        sign[...] = sign_value
        zone[...] = zone_value
        model.solve()
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        return model.objective_value

    return {
        "l1": value(piecewise, -1, 0),
        "l2": value(squares, -1, 0) ** 0.5,
        "deadzone": value(piecewise, 1, DEADZONE),
    }


if __name__ == "__main__":
    print(solve())
