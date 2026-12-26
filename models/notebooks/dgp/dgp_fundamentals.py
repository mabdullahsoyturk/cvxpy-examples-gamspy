"""A small geometric program (notebooks/dgp/dgp_fundamentals.ipynb), solved in the logarithms of the variables."""

import math

import gamspy as gp


def solve():
    m = gp.Container()
    x, y, z = (gp.Variable(m, name) for name in ("x", "y", "z"))
    size, upper, lower = gp.Equation(m, "size"), gp.Equation(m, "upper"), gp.Equation(m, "lower")
    size[...] = 4 * gp.math.exp(x + y + z) + 2 * gp.math.exp(x + z) <= 10
    upper[...] = x <= math.log(2) + y
    lower[...] = y <= math.log(2) + x
    z.lo[...] = 0
    model = gp.Model(m, "monomial", equations=[size, upper, lower], problem="NLP", sense="max", objective=x + y + z)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": math.exp(model.objective_value)} | {v.name: math.exp(v.toValue()) for v in (x, y, z)}


if __name__ == "__main__":
    print(solve())
