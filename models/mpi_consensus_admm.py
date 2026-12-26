"""Sum of four norms and an L1 term minimized by consensus ADMM (mpi_consensus_admm.py).

Upstream redraws its random matrices in every iteration. The data is drawn once here and is smaller (30 x 60 instead
of 500 x 1000). The five local problems are independent and solved as one second-order cone program per round.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "mpi_consensus_admm.npz")
RHO = 1.0
ROUNDS = 10


def solve():
    A, B = DATA["A"], DATA["b"]
    terms, rows, columns = A.shape
    m = gp.Container()
    f = gp.Set(m, "f", records=[*range(terms), "l1"], description="terms of the objective")
    norm = gp.Set(m, "norm", domain=f, records=range(terms), description="terms that are Euclidean norms")
    i = gp.Set(m, "i", records=range(rows))
    j = gp.Set(m, "j", records=range(columns))
    a = gp.Parameter(m, "a", domain=[norm, i, j], records=A)
    b = gp.Parameter(m, "b", domain=[norm, i], records=B)
    centre = gp.Parameter(m, "centre", domain=[f, j])
    x = gp.Variable(m, "x", domain=[f, j])
    r = gp.Variable(m, "r", domain=[f, i])
    length = gp.Variable(m, "length", type="positive", domain=f)
    size = gp.Variable(m, "size", type="positive", domain=j)

    residual = gp.Equation(m, "residual", domain=[f, i])
    residual[norm, i] = r[norm, i] == gp.Sum(j, a[norm, i, j] * x[norm, j]) + b[norm, i]
    cone = gp.Equation(m, "cone", domain=f)
    cone[norm] = gp.math.sqr(length[norm]) >= gp.Sum(i, gp.math.sqr(r[norm, i]))
    above, below = gp.Equation(m, "above", domain=j), gp.Equation(m, "below", domain=j)
    above[j] = size[j] >= x["l1", j]
    below[j] = size[j] >= -x["l1", j]
    model = gp.Model(
        m,
        "local_step",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=gp.Sum(norm, length[norm])
        + gp.Sum(j, size[j])
        + RHO / 2 * gp.Sum([f, j], gp.math.sqr(x[f, j] - centre[f, j])),
    )
    average, dual = np.zeros(columns), np.zeros((terms + 1, columns))
    for _ in range(ROUNDS):
        centre.setRecords(average - dual)
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        points = x.toDense()
        average = points.mean(axis=0)
        dual = dual + points - average
    value = np.linalg.norm(A @ average + B, axis=1).sum() + np.abs(average).sum()
    return {"admm_objective": float(value)}


if __name__ == "__main__":
    print(solve())
