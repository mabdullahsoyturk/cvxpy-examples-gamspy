"""Matrix completion with the least Perron-Frobenius eigenvalue (notebooks/dgp/pf_matrix_completion.ipynb).

Solved in logarithms: the eigenvalue is the smallest t with X v <= t v for a positive vector v.
"""

import gamspy as gp
import numpy as np

KNOWN = {(0, 0): 1.0, (0, 2): 1.9, (1, 1): 0.8, (2, 0): 3.2, (2, 1): 5.9}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3))
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", domain=[i, j], description="logarithm of the matrix")
    for (row, column), value in KNOWN.items():
        x.fx[str(row), str(column)] = np.log(value)
    v = gp.Variable(m, "v", domain=i, description="logarithm of the vector")
    v.fx["0"] = 0
    t = gp.Variable(m, "t")
    t.l[...] = 10
    bound = gp.Equation(m, "bound", domain=i)
    bound[i] = gp.Sum(j, gp.math.exp(x[i, j] + v[j] - v[i])) <= t
    product = gp.Equation(m, "product")
    product[...] = x["0", "1"] + x["1", "0"] + x["1", "2"] + x["2", "2"] == 0
    model = gp.Model(m, "completion", equations=[bound, product], problem="NLP", sense="min", objective=1 * t)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "X": np.exp(x.toDense()).tolist()}


if __name__ == "__main__":
    print(solve())
