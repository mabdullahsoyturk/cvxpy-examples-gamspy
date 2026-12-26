"""Portfolio with the relativistic value at risk (notebooks/WWW/Relativistic Value at Risk Portfolio.ipynb).

The two power cones per day are solved for psi and theta, which are minimized, so both become explicit convex power
terms. The prices are synthetic.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_relativistic.npz")
ALPHA = 0.05
K = 0.3


def solve():
    Y = 100 * DATA["Y"]  # percent
    days = len(Y)
    m = gp.Container()
    t = gp.Set(m, "t", records=range(days), description="days")
    i = gp.Set(m, "i", records=range(Y.shape[1]), description="assets")
    ret = gp.Parameter(m, "ret", domain=[t, i], records=Y)
    w = gp.Variable(m, "w", type="positive", domain=i)
    w.l[i] = 1 / gp.Card(i)
    shift = gp.Variable(m, "shift")
    shift.l[...] = 1
    z = gp.Variable(m, "z", type="positive")
    z.lo[...] = 1e-3
    z.l[...] = 1
    omega = gp.Variable(m, "omega", type="positive", domain=t)
    omega.lo[t] = 1e-4
    omega.l[t] = 1
    epsilon = gp.Variable(m, "epsilon", type="positive", domain=t, description="magnitude of the upstream epsilon")

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    tail = gp.Equation(m, "tail", domain=t)
    tail[t] = epsilon[t] >= omega[t] - gp.Sum(i, ret[t, i] * w[i]) - shift
    power = gp.math.rpower
    psi = K / (1 + K) * power(epsilon[t], (1 + K) / K) * power(z * (1 + K) / (2 * K), -1 / K)
    theta = K * power(z / (2 * K), 1 / K) * power(omega[t] / (1 - K), -(1 - K) / K)
    base = 1 / (ALPHA * days)
    log_k = (base**K - base**-K) / (2 * K)
    model = gp.Model(
        m,
        "rlvar",
        equations=[budget, tail],
        problem="NLP",
        sense="min",
        objective=shift + log_k * z + gp.Sum(t, psi + theta),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value / 100}


if __name__ == "__main__":
    print(solve())
