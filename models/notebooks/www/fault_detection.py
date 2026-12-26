"""Detection of faults from noisy sensors by a relaxed maximum likelihood problem (notebooks/WWW/fault_detection.ipynb).

500 faults and 100 sensors instead of 2000 and 200.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_fault_detection.npz")


def solve():
    A = DATA["A"]
    m = gp.Container()
    i, j = gp.Set(m, "i", records=range(A.shape[0])), gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    y = gp.Parameter(m, "y", domain=i, records=DATA["y"])
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.up[j] = 1
    r = gp.Variable(m, "r", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) - y[i]
    cost = gp.Sum(i, gp.math.sqr(r[i])) + float(DATA["tau"]) * gp.Sum(j, x[j])
    model = gp.Model(m, "faults", equations=[residual], problem="QCP", sense="min", objective=cost)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value, "faults": np.flatnonzero(x.toDense() >= 0.5).tolist()}


if __name__ == "__main__":
    print(solve())
