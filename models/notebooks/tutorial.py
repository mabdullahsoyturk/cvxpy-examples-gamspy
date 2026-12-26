"""First steps: small problems, statuses, bounded least squares and a trade-off curve (notebooks/tutorial.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "tutorial.npz")
WEIGHTS = np.logspace(-4, 6)[::7]
OPTIMAL = (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)


def two_variables():
    m = gp.Container()
    x, y = gp.Variable(m, "x"), gp.Variable(m, "y")
    limit = gp.Parameter(m, "limit", records=1)
    total, at_most, gap = gp.Equation(m, "total"), gp.Equation(m, "at_most"), gp.Equation(m, "gap")
    total[...] = x + y == limit
    at_most[...] = x + y <= limit
    gap[...] = x - y >= 1
    first = gp.Model(m, "first", equations=[total, gap], problem="QCP", sense="min", objective=gp.math.sqr(x - y))
    maximum = gp.Model(m, "maximum", equations=[total, gap], problem="LP", sense="max", objective=x + y)
    relaxed = gp.Model(m, "relaxed", equations=[at_most, gap], problem="LP", sense="max", objective=x + y)
    values = []
    for model, bound in ((first, 1), (maximum, 1), (relaxed, 3)):
        limit[...] = bound
        model.solve()
        assert model.status in OPTIMAL
        values.append(model.objective_value)
    return values


def statuses():
    m = gp.Container()
    x = gp.Variable(m, "x")
    low, high = gp.Equation(m, "low"), gp.Equation(m, "high")
    low[...] = x >= 1
    high[...] = x <= 0
    infeasible = gp.Model(m, "infeasible", equations=[low, high], problem="LP", sense="min", objective=1 * x)
    infeasible.solve()
    unbounded = gp.Model(m, "unbounded", problem="LP", sense="min", objective=1 * x)
    unbounded.solve(solver="CPLEX", solver_options={"preind": 0})  # presolve cannot tell the two statuses apart
    return (
        infeasible.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution),
        unbounded.status in (gp.ModelStatus.Unbounded, gp.ModelStatus.UnboundedNoSolution),
    )


def least_squares(A, b, weights, bounded):
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    rhs = gp.Parameter(m, "rhs", domain=i, records=b)
    weight = gp.Parameter(m, "weight", description="weight of the L1 norm")
    plus, minus = gp.Variable(m, "plus", "positive", domain=j), gp.Variable(m, "minus", "positive", domain=j)
    if bounded:
        plus.up[j] = 1
        minus.up[j] = 0
    residual = gp.Sum(j, a[i, j] * (plus[j] - minus[j])) - rhs[i]
    objective = gp.Sum(i, gp.math.sqr(residual)) + weight * gp.Sum(j, plus[j] + minus[j])
    model = gp.Model(m, "least_squares", problem="QCP", sense="min", objective=objective)
    values = []
    for value in weights:
        weight[...] = value
        model.solve(solver="CPLEX", solver_options={"barepcomp": 1e-10})
        assert model.status in OPTIMAL
        values.append(model.objective_value)
    return values


def solve():
    first, maximum, relaxed = two_variables()
    infeasible, unbounded = statuses()
    return {
        "objective": first,
        "first": first,
        "maximum": maximum,
        "relaxed": relaxed,
        "infeasible": infeasible,
        "unbounded": unbounded,
        "box_least_squares": least_squares(DATA["A_box"], DATA["b_box"], [0], bounded=True)[0],
        "tradeoff": least_squares(DATA["A"], DATA["b"], WEIGHTS, bounded=False),
    }


if __name__ == "__main__":
    print(solve())
