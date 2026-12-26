"""Dual value of a constraint, and a sum of two norms (notebooks/advanced.ipynb)."""

import gamspy as gp

OPTIMAL = (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)


def solve():
    m = gp.Container()
    x, y = gp.Variable(m, "x"), gp.Variable(m, "y")
    total, gap = gp.Equation(m, "total"), gp.Equation(m, "gap")
    total[...] = x + y == 1
    gap[...] = x - y >= 1
    dual = gp.Model(m, "dual", equations=[total, gap], problem="QCP", sense="min", objective=gp.math.sqr(x - y))
    dual.solve()
    assert dual.status in OPTIMAL

    j = gp.Set(m, "j", records=range(2))
    z = gp.Variable(m, "z", type="positive", domain=j)  # the L1 norm is the sum, since z >= 2
    z.lo[j] = 2
    length = gp.Variable(m, "length", type="positive")
    cone = gp.Equation(m, "cone")
    cone[...] = gp.Sum(j, gp.math.sqr(z[j])) <= gp.math.sqr(length)
    norms = gp.Model(m, "norms", equations=[cone], problem="QCP", sense="min", objective=length + gp.Sum(j, z[j]))
    norms.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
    assert norms.status in OPTIMAL
    return {"objective": dual.objective_value, "dual": gap.records["marginal"][0], "norms": norms.objective_value}


if __name__ == "__main__":
    print(solve())
