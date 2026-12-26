"""Rank-one factorization of a matrix with missing entries (notebooks/dgp/rank_one_nmf.ipynb).

Minimizes the sum of the relative deviations, in logarithms of all variables.
"""

import gamspy as gp
import numpy as np

KNOWN = {(0, 0): 1.0, (0, 2): 1.9, (1, 1): 0.8, (2, 0): 3.2, (2, 1): 5.9}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3))
    j = gp.Set(m, "j", records=range(3))
    a = gp.Variable(m, "a", domain=[i, j], description="logarithm of the matrix")
    for (row, column), value in KNOWN.items():
        a.fx[str(row), str(column)] = np.log(value)
    x, y = gp.Variable(m, "x", domain=i), gp.Variable(m, "y", domain=j)
    t = gp.Variable(m, "t", domain=[i, j], description="relative deviation")
    gap = a[i, j] - x[i] - y[j]
    above, below = gp.Equation(m, "above", domain=[i, j]), gp.Equation(m, "below", domain=[i, j])
    above[i, j] = gp.math.exp(gap) <= t[i, j]
    below[i, j] = gp.math.exp(-gap) <= t[i, j]
    scale = gp.Equation(m, "scale")
    scale[...] = gp.Sum(i, x[i]) == 0
    model = gp.Model(
        m, "nmf", equations=[above, below, scale], problem="NLP", sense="min", objective=gp.Sum([i, j], t[i, j])
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    outer = np.exp(np.add.outer(x.toDense(), y.toDense()))
    return {"objective": model.objective_value, "outer_product": outer.tolist()}


if __name__ == "__main__":
    print(solve())
