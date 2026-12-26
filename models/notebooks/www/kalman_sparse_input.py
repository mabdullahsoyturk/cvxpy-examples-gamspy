"""Recovery of a trajectory with a piecewise constant input (notebooks/WWW/alt_versions/kalman_sparse_input.ipynb).

Three variants: noisy positions, positions with outliers and missing positions. 200 time steps instead of 1000.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_kalman_sparse_input.npz")
HORIZON = 10
DAMPING = 1


def solve():
    steps = DATA["y_noise"].shape[1]
    delta = HORIZON / (steps - 1)
    m = gp.Container()
    d = gp.Set(m, "d", records=["x", "y"], description="coordinates")
    t = gp.Set(m, "t", records=range(steps))
    present = gp.Set(m, "present", domain=t, records=DATA["present"], description="observed steps of the last variant")
    noisy = gp.Parameter(m, "noisy", domain=[d, t], records=DATA["y_noise"])
    outliers = gp.Parameter(m, "outliers", domain=[d, t], records=DATA["y_outliers"])
    missing = gp.Parameter(
        m,
        "missing",
        domain=[d, t],
        records=[(c, s, v) for c, row in zip("xy", DATA["y_missing"]) for s, v in zip(DATA["present"], row)],
    )
    position, speed = gp.Variable(m, "position", domain=[d, t]), gp.Variable(m, "speed", domain=[d, t])
    u = gp.Variable(m, "u", domain=[d, t], description="input")
    change = gp.Variable(m, "change", type="positive", domain=[d, t], description="absolute change of the input")
    error = gp.Variable(m, "error", domain=[d, t])
    norm = gp.Variable(m, "norm", type="positive", domain=d)
    size = gp.Variable(m, "size", type="positive", domain=[d, t], description="absolute error")

    move, accelerate = gp.Equation(m, "move", domain=[d, t]), gp.Equation(m, "accelerate", domain=[d, t])
    step = gp.Ord(t) < steps
    move[d, t].where[step] = position[d, t.lead(1)] == (
        position[d, t] + (1 - DAMPING * delta / 2) * delta * speed[d, t] + delta**2 / 2 * u[d, t]
    )
    accelerate[d, t].where[step] = speed[d, t.lead(1)] == (1 - DAMPING * delta) * speed[d, t] + delta * u[d, t]
    up, down = gp.Equation(m, "up", domain=[d, t]), gp.Equation(m, "down", domain=[d, t])
    up[d, t].where[step] = change[d, t] >= u[d, t] - u[d, t.lead(1)]
    down[d, t].where[step] = change[d, t] >= u[d, t.lead(1)] - u[d, t]
    observe = gp.Equation(m, "observe", domain=[d, t])
    observe[d, t] = error[d, t] == position[d, t] - noisy[d, t]
    cone = gp.Equation(m, "cone", domain=d)
    cone[d] = gp.math.sqr(norm[d]) >= gp.Sum(t, gp.math.sqr(error[d, t]))
    above, below = gp.Equation(m, "above", domain=[d, t]), gp.Equation(m, "below", domain=[d, t])
    above[d, t] = size[d, t] >= position[d, t] - outliers[d, t]
    below[d, t] = size[d, t] >= outliers[d, t] - position[d, t]

    variation = gp.Sum([d, t], change[d, t].where[step]) / steps
    squares = gp.Sum([d, present], gp.math.sqr(position[d, present] - missing[d, present])) / gp.Card(present)
    dynamics = [move, accelerate, up, down]
    models = {
        "noise": gp.Model(
            m,
            "noise",
            equations=[*dynamics, observe, cone],
            problem="QCP",
            sense="min",
            objective=gp.Sum(d, norm[d]) / steps + 0.1 * variation,
        ),
        "outliers": gp.Model(
            m,
            "with_outliers",
            equations=[*dynamics, above, below],
            problem="LP",
            sense="min",
            objective=gp.Sum([d, t], size[d, t]) / steps + variation,
        ),
        "missing": gp.Model(
            m, "with_gaps", equations=dynamics, problem="QCP", sense="min", objective=squares + variation
        ),
    }
    for model in models.values():
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10, "barepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {name: model.objective_value for name, model in models.items()}


if __name__ == "__main__":
    print(solve())
