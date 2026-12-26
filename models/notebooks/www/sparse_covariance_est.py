"""Sparse inverse covariance estimation (notebooks/WWW/sparse_covariance_est.ipynb).

The matrix is written as S = L L', so log det S is twice the sum of the logarithms of the diagonal of L. The NLP is
solved locally.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_sparse_covariance.npz")


def solve():
    Y = DATA["Y"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(Y)))
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    y = gp.Parameter(m, "y", domain=[i, j], records=Y, description="sample covariance")
    alpha = gp.Parameter(m, "alpha", description="bound on the L1 norm")
    factor = gp.Variable(m, "factor", domain=[i, k], description="lower triangular factor L")
    factor.fx[i, k].where[gp.Ord(k) > gp.Ord(i)] = 0
    factor.lo[i, i] = 1e-4
    factor.l[i, i] = 0.3
    plus, minus = gp.Variable(m, "plus", "positive", [i, j]), gp.Variable(m, "minus", "positive", [i, j])
    s = gp.Variable(m, "s", domain=[i, j])
    psd, split = gp.Equation(m, "psd", domain=[i, j]), gp.Equation(m, "split", domain=[i, j])
    psd[i, j] = s[i, j] == gp.Sum(k, factor[i, k] * factor[j, k])
    split[i, j] = s[i, j] == plus[i, j] - minus[i, j]
    size = gp.Equation(m, "size")
    size[...] = gp.Sum([i, j], plus[i, j] + minus[i, j]) <= alpha
    likelihood = 2 * gp.Sum(i, gp.math.log(factor[i, i])) - gp.Sum([i, j], s[i, j] * y[j, i])
    model = gp.Model(m, "covariance", equations=[psd, split, size], problem="NLP", sense="max", objective=likelihood)
    objectives = []
    for value in (10, 2, 1):
        alpha[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
