"""Kalman filter with a quadratic and with a robust penalty on the noise (notebooks/WWW/robust_kalman.ipynb).

200 time steps instead of 1000. The Huber function of the norm is the minimum of s^2 + 2 rho e over norm <= s + e.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_robust_kalman.npz")
HORIZON = 50
DAMPING = 0.05


def solve():
    y_data = DATA["y"]
    steps = y_data.shape[1]
    delta = HORIZON / (steps - 1)
    m = gp.Container()
    d = gp.Set(m, "d", records=["x", "y"], description="coordinates")
    t = gp.Set(m, "t", records=range(steps + 1))
    seen = gp.Set(m, "seen", domain=t, records=range(steps), description="steps with an observation")
    y = gp.Parameter(m, "y", domain=[d, seen], records=y_data)
    position, speed = gp.Variable(m, "position", domain=[d, t]), gp.Variable(m, "speed", domain=[d, t])
    w = gp.Variable(m, "w", domain=[d, t], description="input")
    v = gp.Variable(m, "v", domain=[d, t], description="measurement noise")
    square = gp.Variable(m, "square", type="positive", domain=t, description="quadratic part of the noise")
    excess = gp.Variable(m, "excess", type="positive", domain=t, description="linear part of the noise")
    norm = gp.Variable(m, "norm", type="positive", domain=t)

    move, accelerate = gp.Equation(m, "move", domain=[d, t]), gp.Equation(m, "accelerate", domain=[d, t])
    move[d, seen[t]] = position[d, t.lead(1)] == (
        position[d, t] + (1 - DAMPING * delta / 2) * delta * speed[d, t] + delta**2 / 2 * w[d, t]
    )
    accelerate[d, seen[t]] = speed[d, t.lead(1)] == (1 - DAMPING * delta) * speed[d, t] + delta * w[d, t]
    observe = gp.Equation(m, "observe", domain=[d, t])
    observe[d, seen] = y[d, seen] == position[d, seen] + v[d, seen]
    parts, cone = gp.Equation(m, "parts", domain=t), gp.Equation(m, "cone", domain=t)
    parts[seen] = norm[seen] == square[seen] + excess[seen]
    cone[seen] = gp.math.sqr(norm[seen]) >= gp.Sum(d, gp.math.sqr(v[d, seen]))

    effort = gp.Sum([d, seen], gp.math.sqr(w[d, seen]))
    quadratic = 0.08 * gp.Sum([d, seen], gp.math.sqr(v[d, seen]))
    huber = 2 * gp.Sum(seen, gp.math.sqr(square[seen]) + 2 * 2 * excess[seen])
    dynamics = [move, accelerate, observe]
    common = {"problem": "QCP", "sense": "min"}
    models = {
        "kalman": gp.Model(m, "kalman", equations=dynamics, objective=effort + quadratic, **common),
        "robust": gp.Model(m, "robust", equations=[*dynamics, parts, cone], objective=effort + huber, **common),
    }
    for model in models.values():
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10, "barepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {name: model.objective_value for name, model in models.items()}


if __name__ == "__main__":
    print(solve())
