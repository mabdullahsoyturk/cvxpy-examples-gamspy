"""Second-order cone program (notebooks/WWW/socp.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_socp.npz")


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=range(3), description="cones")
    i, e = gp.Set(m, "i", records=range(5)), gp.Set(m, "e", records=range(5))
    j = gp.Set(m, "j", records=range(10))
    f = gp.Parameter(m, "f", domain=j, records=DATA["f"])
    a = gp.Parameter(m, "a", domain=[k, i, j], records=DATA["A"])
    b = gp.Parameter(m, "b", domain=[k, i], records=DATA["b"])
    c = gp.Parameter(m, "c", domain=[k, j], records=DATA["c"])
    d = gp.Parameter(m, "d", domain=k, records=DATA["d"])
    lhs = gp.Parameter(m, "lhs", domain=[e, j], records=DATA["F"])
    rhs = gp.Parameter(m, "rhs", domain=e, records=DATA["g"])
    x = gp.Variable(m, "x", domain=j)
    y = gp.Variable(m, "y", domain=[k, i])
    s = gp.Variable(m, "s", type="positive", domain=k)
    define_y, define_s = gp.Equation(m, "define_y", domain=[k, i]), gp.Equation(m, "define_s", domain=k)
    define_y[k, i] = y[k, i] == gp.Sum(j, a[k, i, j] * x[j]) + b[k, i]
    define_s[k] = s[k] == gp.Sum(j, c[k, j] * x[j]) + d[k]
    cone = gp.Equation(m, "cone", domain=k)
    cone[k] = gp.math.sqr(s[k]) >= gp.Sum(i, gp.math.sqr(y[k, i]))
    equality = gp.Equation(m, "equality", domain=e)
    equality[e] = gp.Sum(j, lhs[e, j] * x[j]) == rhs[e]
    model = gp.Model(
        m, "socp", equations=m.getEquations(), problem="QCP", sense="min", objective=gp.Sum(j, f[j] * x[j])
    )
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
