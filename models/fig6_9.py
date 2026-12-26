"""Trade-off between fidelity and smoothness of a signal, both as Euclidean norms (fig6_9.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "fig6_9.npz")


def solve():
    corrupt = DATA["corrupt"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(len(corrupt)))
    signal = gp.Parameter(m, "signal", domain=t, records=corrupt)
    weight = gp.Parameter(m, "weight")
    x = gp.Variable(m, "x", domain=t)
    error, step = gp.Variable(m, "error", domain=t), gp.Variable(m, "step", domain=t)
    fidelity = gp.Variable(m, "fidelity", type="positive", description="norm of the error")
    roughness = gp.Variable(m, "roughness", type="positive", description="norm of the steps")
    define_error, define_step = gp.Equation(m, "define_error", domain=t), gp.Equation(m, "define_step", domain=t)
    define_error[t] = error[t] == x[t] - signal[t]
    define_step[t] = step[t] == x[t] - x[t.lag(1)]  # the first step is x itself, as in the upstream matrix
    cone_error, cone_step = gp.Equation(m, "cone_error"), gp.Equation(m, "cone_step")
    cone_error[...] = gp.math.sqr(fidelity) >= gp.Sum(t, gp.math.sqr(error[t]))
    cone_step[...] = gp.math.sqr(roughness) >= gp.Sum(t, gp.math.sqr(step[t]))
    model = gp.Model(
        m,
        "smoothing",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=fidelity + weight * roughness,
    )
    objectives = []
    for value in np.linspace(0, 50, 10):
        weight[...] = value
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
