"""Sparse recovery with the L1 norm and with a sum of square roots (nlp_examples/sparse_recovery.ipynb).

Three single trials replace the 100 trials for each point of a grid. The nonconvex problem is solved locally from the
L1 solution, and its square roots are shifted by a small constant to stay differentiable at zero.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_sparse_recovery.npz")
SHIFT = 1e-8


def recover(A, signal):
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    y = gp.Parameter(m, "y", domain=i, records=A @ signal)
    plus, minus = gp.Variable(m, "plus", "positive", domain=j), gp.Variable(m, "minus", "positive", domain=j)
    measure = gp.Equation(m, "measure", domain=i)
    measure[i] = gp.Sum(j, a[i, j] * (plus[j] - minus[j])) == y[i]
    size = plus[j] + minus[j]
    convex = gp.Model(m, "convex", equations=[measure], problem="LP", sense="min", objective=gp.Sum(j, size))
    roots = gp.Sum(j, gp.math.sqrt(size + SHIFT))
    nonconvex = gp.Model(m, "nonconvex", equations=[measure], problem="NLP", sense="min", objective=roots)

    def result():
        x = plus.toDense() - minus.toDense()
        return x, bool(np.linalg.norm(x - signal) <= 1e-2 * np.linalg.norm(signal))

    convex.solve()
    assert convex.status == gp.ModelStatus.OptimalGlobal
    _, l1_recovered = result()
    nonconvex.solve(solver="CONOPT")
    assert nonconvex.status == gp.ModelStatus.OptimalLocal
    x, half_recovered = result()
    return convex.objective_value, l1_recovered, float(np.sqrt(np.abs(x)).sum()), half_recovered


def solve():
    trials = [recover(DATA[f"A{k}"], x0) for k, x0 in enumerate(DATA["x0"])]
    l1, l1_recovered, half, half_recovered = zip(*trials)
    return {
        "l1_objective": list(l1),
        "l1_recovered": list(l1_recovered),
        "half_objective": half[0],
        "half_recovered": list(half_recovered),
    }


if __name__ == "__main__":
    print(solve())
