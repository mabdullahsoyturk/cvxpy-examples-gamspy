"""Largest minimum signal to interference ratio by bisection (notebooks/WWW/maximise_minimum_SINR_BV4.20.ipynb).

For every trial value the linear program minimizes the largest violation of the interference limits, so the trial is
feasible if the optimum is zero or less. Upstream solves a feasibility problem.
"""

import gamspy as gp
import numpy as np

GAIN = 0.1 + 0.5 * np.eye(5)
GROUPS = [("g1", 0), ("g1", 1), ("g2", 2), ("g2", 3), ("g2", 4)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="transmitters and receivers")
    j = gp.Alias(m, "j", i)
    g = gp.Set(m, "g", records=["g1", "g2"], description="groups")
    member = gp.Set(m, "member", domain=[g, i], records=GROUPS)
    gain = gp.Parameter(m, "gain", domain=[i, j], records=GAIN)
    alpha = gp.Parameter(m, "alpha", description="inverse of the ratio")
    p = gp.Variable(m, "p", type="positive", domain=i, description="power")
    p.up[i] = 1
    violation = gp.Variable(m, "violation")
    interference = gp.Equation(m, "interference", domain=i)
    interference[i] = gp.Sum(j.where[gp.Ord(i) != gp.Ord(j)], gain[i, j] * p[j]) + 0.1 <= (
        alpha * gain[i, i] * p[i] + violation
    )
    received = gp.Equation(m, "received", domain=i)
    received[i] = gp.Sum(j, gain[i, j] * p[j]) <= 4 / gp.Card(i)
    group = gp.Equation(m, "group", domain=g)
    group[g] = gp.Sum(member[g, i], p[i]) / gp.Sum(member[g, i], 1) <= 1.8
    model = gp.Model(m, "sinr", equations=m.getEquations(), problem="LP", sense="min", objective=1 * violation)

    lower, upper = 0.0, 1e4
    while upper - lower > 0.001:
        trial = (lower + upper) / 2
        alpha[...] = trial
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        if model.objective_value <= 1e-9:
            upper = trial
        else:
            lower = trial
    return {"lower": lower, "upper": upper}


if __name__ == "__main__":
    print(solve())
