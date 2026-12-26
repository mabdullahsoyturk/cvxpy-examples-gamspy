"""Optimal value as a function of the constraint level, exercise 5.1 of Boyd and Vandenberghe (ex_5_1.py)."""

import gamspy as gp
import numpy as np


def solve():
    m = gp.Container()
    level = gp.Parameter(m, "level")
    x = gp.Variable(m, "x")
    x.l[...] = 3
    limit = gp.Equation(m, "limit")
    limit[...] = gp.math.sqr(x) - 6 * x + 8 <= level
    model = gp.Model(m, "perturbed", equations=[limit], problem="QCP", sense="min", objective=gp.math.sqr(x) + 1)
    objectives = []
    for value in np.linspace(-0.9, 10, num=50):
        level[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
