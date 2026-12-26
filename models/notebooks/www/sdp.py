"""Semidefinite program with three trace constraints (notebooks/WWW/sdp.ipynb).

The matrix is written as X = L L' with a lower triangular L and the NLP is solved locally.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_sdp.npz")


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=range(3), description="constraints")
    i = gp.Set(m, "i", records=range(3))
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    cost = gp.Parameter(m, "cost", domain=[i, j], records=DATA["C"])
    a = gp.Parameter(m, "a", domain=[c, i, j], records=DATA["A"])
    b = gp.Parameter(m, "b", domain=c, records=DATA["b"])
    factor = gp.Variable(m, "factor", domain=[i, k], description="lower triangular factor L")
    factor.fx[i, k].where[gp.Ord(k) > gp.Ord(i)] = 0
    factor.l[i, k].where[gp.Ord(k) <= gp.Ord(i)] = 1
    x = gp.Variable(m, "x", domain=[i, j])
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[i, j] = x[i, j] == gp.Sum(k, factor[i, k] * factor[j, k])
    trace = gp.Equation(m, "trace", domain=c)
    trace[c] = gp.Sum([i, j], a[c, i, j] * x[j, i]) == b[c]
    model = gp.Model(
        m,
        "sdp",
        equations=[psd, trace],
        problem="NLP",
        sense="min",
        objective=gp.Sum([i, j], cost[i, j] * x[j, i]),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
