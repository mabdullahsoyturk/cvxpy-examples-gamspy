"""Least squares over the points of {-1, 1}^20 with a hand-written branch and bound (branch_and_bound.py).

Upstream solves one box-constrained relaxation per node. Here up to 40 open nodes with the best bounds are taken from
the queue at once and their independent relaxations are solved as one model.
"""

from pathlib import Path
from queue import PriorityQueue

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "branch_and_bound.npz")
BATCH = 40


def solve():
    A, B = DATA["A"], DATA["b"]
    size = A.shape[1]
    m = gp.Container()
    n = gp.Set(m, "n", records=range(BATCH), description="nodes of the batch")
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(size))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=B)
    fixed = gp.Parameter(m, "fixed", domain=[n, j], description="-1 or 1 for fixed entries, otherwise 0")
    x = gp.Variable(m, "x", domain=[n, j])
    r = gp.Variable(m, "r", domain=[n, i])
    residual = gp.Equation(m, "residual", domain=[n, i])
    residual[n, i] = r[n, i] == gp.Sum(j, a[i, j] * x[n, j]) - b[i]
    model = gp.Model(
        m,
        "relaxation",
        equations=[residual],
        problem="QCP",
        sense="min",
        objective=gp.Sum([n, i], gp.math.sqr(r[n, i])),
    )

    best, best_x = np.inf, None
    nodes = PriorityQueue()
    nodes.put((-np.inf, ()))
    while not nodes.empty():
        batch = [nodes.get() for _ in range(min(BATCH, nodes.qsize()))]
        batch = [choices for bound, choices in batch if bound < best]
        if not batch:
            break
        values = np.zeros((BATCH, size))
        for row, choices in zip(values, batch):
            row[: len(choices)] = choices
        fixed.setRecords(values)
        x.lo[n, j] = -1
        x.up[n, j] = 1
        x.fx[n, j].where[fixed[n, j] != 0] = fixed[n, j]
        model.solve(solver="CPLEX")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex QP
        points, residuals = x.toDense(), r.toDense()
        bounds = (residuals**2).sum(axis=1)
        for choices, point, bound in zip(batch, points, bounds):
            rounded = np.where(point >= 0, 1.0, -1.0)
            value = float(np.sum((A @ rounded - B) ** 2))
            if value < best:
                best, best_x = value, rounded.tolist()
            if len(choices) < size and bound < best:
                for choice in (-1, 1):
                    nodes.put((float(bound), (*choices, choice)))
    return {"objective": best, "x": best_x}


if __name__ == "__main__":
    print(solve())
