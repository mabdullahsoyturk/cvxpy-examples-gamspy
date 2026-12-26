"""Sensitivity of the solution of a geometric program (notebooks/derivatives/fundamentals.ipynb).

The derivatives are central differences of solutions, where upstream differentiates through the solver.
"""

import gamspy as gp
import numpy as np

PARAMETERS = np.array([2.0, 1.0, 0.5])
STEP = 1e-3
CHANGE = 0.01
ETA = 0.5


def build():
    m = gp.Container()
    a, b, c = (gp.Parameter(m, name) for name in ("a", "b", "c"))
    logs = [gp.Variable(m, name) for name in ("x", "y", "z")]
    x, y, z = logs
    area = gp.Equation(m, "area")
    area[...] = a * (gp.math.exp(x + y) + gp.math.exp(x + z) + gp.math.exp(y + z)) <= b
    power = gp.Equation(m, "power")
    power[...] = x >= c * y
    model = gp.Model(m, "program", equations=[area, power], problem="NLP", sense="max", objective=x + y + z)

    def solution(values):
        for parameter, value in zip((a, b, c), values):
            parameter[...] = float(value)
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex
        return np.exp([v.toValue() for v in logs])

    return solution


def solve():
    solution = build()
    x = solution(PARAMETERS)
    jacobian = np.array([(solution(PARAMETERS + s) - solution(PARAMETERS - s)) / (2 * STEP) for s in STEP * np.eye(3)])
    gradient = jacobian @ x  # of half the squared length of the solution
    return {
        "objective": float(1 / np.prod(x)),
        "solution": x.tolist(),
        "change": (CHANGE * jacobian.sum(axis=0)).tolist(),
        "perturbed": solution(PARAMETERS + CHANGE).tolist(),
        "original": float(x @ x / 2),
        "predicted": float(x @ x / 2 - ETA * gradient @ gradient),
        "actual": float(np.sum(solution(PARAMETERS - ETA * gradient) ** 2) / 2),
    }


if __name__ == "__main__":
    print(solve())
