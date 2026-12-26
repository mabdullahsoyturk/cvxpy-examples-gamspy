"""Diagonal scaling with minimum condition number (notebooks/WWW/min_condition_number_by_scaling.ipynb).

Upstream bisects on the largest generalized eigenvalue t of (M' P M, Q); here t is a variable and t Q - M' P M is
written as L L'. The upstream lower bound M' P M - Q >= 0.001 I is elementwise, although the derivation needs a matrix
inequality; "objective" reproduces this and "objective_matrix_inequality" is the corrected problem. For this data both
lead to the same scaling. The problems are homogeneous in P and Q, so Q is normalized and the margin 0.001, which is
negligible for large P and Q, is dropped. The NLPs are solved locally.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_min_condition_number.npz")


def solve():
    M = DATA["M"]
    m = gp.Container()
    r = gp.Set(m, "r", records=range(M.shape[0]), description="rows")
    i = gp.Set(m, "i", records=range(M.shape[1]), description="columns")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    a = gp.Parameter(m, "a", domain=[r, i], records=M)
    p = gp.Variable(m, "p", type="positive", domain=r)
    q = gp.Variable(m, "q", type="positive", domain=i)
    t = gp.Variable(m, "t")
    p.l[r] = 1
    q.lo[i] = 1e-4
    q.l[i] = 0.5
    t.l[...] = 5
    upper = gp.Variable(m, "upper", domain=[i, j], description="factor of t Q - M' P M")
    lower = gp.Variable(m, "lower", domain=[i, j], description="factor of M' P M - Q")
    upper.l[i, j].where[gp.Ord(j) <= gp.Ord(i)] = 0.5
    lower.l[i, j].where[gp.Ord(j) <= gp.Ord(i)] = 0.5

    scaled = gp.Sum(r, a[r, i] * p[r] * a[r, j])
    diagonal = gp.Ord(i) == gp.Ord(j)
    triangle = gp.Ord(i) >= gp.Ord(j)
    inner = (gp.Ord(k) <= gp.Ord(i)) & (gp.Ord(k) <= gp.Ord(j))
    normalize = gp.Equation(m, "normalize")
    normalize[...] = gp.Sum(i, q[i]) == 1
    above = gp.Equation(m, "above", domain=[i, j])
    above[i, j].where[triangle] = (t * q[i]).where[diagonal] - scaled == gp.Sum(
        k.where[inner], upper[i, k] * upper[j, k]
    )
    elementwise = gp.Equation(m, "elementwise", domain=[i, j])
    elementwise[i, j].where[triangle] = scaled - q[i].where[diagonal] >= 0
    below = gp.Equation(m, "below", domain=[i, j])
    below[i, j].where[triangle] = scaled - q[i].where[diagonal] == gp.Sum(k.where[inner], lower[i, k] * lower[j, k])

    out = {}
    for name, bound in (("objective", elementwise), ("objective_matrix_inequality", below)):
        model = gp.Model(m, name, equations=[normalize, above, bound], problem="NLP", sense="min", objective=1 * t)
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        out[name] = model.objective_value
        balanced = np.sqrt(p.toDense())[:, None] * M / np.sqrt(q.toDense())
        out[name.replace("objective", "condition_number")] = float(np.linalg.cond(balanced))
    return out


if __name__ == "__main__":
    print(solve())
