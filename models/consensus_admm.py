"""Lasso split into two terms and solved by consensus ADMM (consensus_admm.py, identical to admm_lasso.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "consensus_admm.npz")
GAMMA = 0.1
RHO = 1.0
ROUNDS = 50


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]))
    j = gp.Set(m, "j", records=range(A.shape[1]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    centre = gp.Parameter(m, "centre", domain=j, description="point of the proximal step")
    x = gp.Variable(m, "x", domain=j)
    r = gp.Variable(m, "r", domain=i)
    size = gp.Variable(m, "size", type="positive", domain=j, description="absolute value of x")
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == gp.Sum(j, a[i, j] * x[j]) - b[i]
    above, below = gp.Equation(m, "above", domain=j), gp.Equation(m, "below", domain=j)
    above[j] = size[j] >= x[j]
    below[j] = size[j] >= -x[j]

    fit = gp.Sum(i, gp.math.sqr(r[i]))
    penalty = GAMMA * gp.Sum(j, size[j])
    proximal = RHO / 2 * gp.Sum(j, gp.math.sqr(x[j] - centre[j]))
    common = {"problem": "QCP", "sense": "min"}
    fit_step = gp.Model(m, "fit_step", equations=[residual], objective=fit + proximal, **common)
    penalty_step = gp.Model(m, "penalty_step", equations=[above, below], objective=penalty + proximal, **common)
    joint = gp.Model(m, "joint", equations=[residual, above, below], objective=fit + penalty, **common)

    def point(model):
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
        return x.toDense()

    average, dual = np.zeros(len(j)), np.zeros((2, len(j)))
    for _ in range(ROUNDS):
        points = []
        for k, model in enumerate((fit_step, penalty_step)):
            centre.setRecords(average - dual[k])
            points.append(point(model))
        average = np.mean(points, axis=0)
        dual = dual + points - average
    value = np.sum((A @ average - DATA["b"]) ** 2) + GAMMA * np.abs(average).sum()
    point(joint)
    return {"objective": joint.objective_value, "admm_objective": float(value)}


if __name__ == "__main__":
    print(solve())
