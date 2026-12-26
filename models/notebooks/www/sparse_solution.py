"""Sparse points of a polyhedron with L1 and reweighted L1 heuristics (notebooks/WWW/sparse_solution.ipynb).

The L1 problem is also the one of "Solver Tolerances.ipynb".
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_sparse_solution.npz")
DELTA = 1e-8
ROUNDS = 15


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    weight = gp.Parameter(m, "weight", domain=j)
    weight[j] = 1
    plus, minus = gp.Variable(m, "plus", "positive", domain=j), gp.Variable(m, "minus", "positive", domain=j)
    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, a[i, j] * (plus[j] - minus[j])) <= b[i]
    model = gp.Model(
        m,
        "sparse",
        equations=[rows],
        problem="LP",
        sense="min",
        objective=gp.Sum(j, weight[j] * (plus[j] + minus[j])),
    )
    objectives, nonzeros = [], []
    for _ in range(ROUNDS):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        size = np.abs(plus.toDense() - minus.toDense())
        objectives.append(model.objective_value)
        nonzeros.append(int(np.sum(size > DELTA)))
        weight.setRecords(1 / (DELTA + size))
    return {"objective": objectives[0], "nnz_l1": nonzeros[0], "nnz_log": nonzeros[-1]}


if __name__ == "__main__":
    print(solve())
