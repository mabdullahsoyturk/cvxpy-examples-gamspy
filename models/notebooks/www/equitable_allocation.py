"""Fair division of a budget with several welfare functions (notebooks/WWW/equitable_allocation.ipynb).

Sums of the k smallest benefits are modelled linearly. The power mean (sum u^p)^(1/p) is increasing in the sum for
p > 0 and decreasing for p < 0, so the sum is optimized and the mean computed afterwards.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

COST = np.load(Path(__file__).resolve().parents[3] / "data" / "www_equitable_allocation.npz")["cost"]
BUDGET = 100
EQUAL = BUDGET / COST.sum()


def solve():
    size = len(COST)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(size), description="recipients")
    k = gp.Alias(m, "k", i)
    cost = gp.Parameter(m, "cost", domain=i, records=COST)
    level = gp.Parameter(m, "level", description="floors relative to equal benefits")
    offset = gp.Parameter(m, "offset")
    p = gp.Parameter(m, "p", description="exponent of the power mean")
    u = gp.Variable(m, "u", type="positive", domain=i, description="benefit")
    threshold = gp.Variable(m, "threshold", domain=k)
    short = gp.Variable(m, "short", type="positive", domain=[k, i], description="benefit missing to the threshold")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, cost[i] * u[i]) <= BUDGET
    shortage = gp.Equation(m, "shortage", domain=[k, i])
    shortage[k, i] = short[k, i] >= threshold[k] - u[i]
    smallest = gp.Ord(k) * threshold[k] - gp.Sum(i, short[k, i])  # sum of the k smallest benefits
    floor = gp.Equation(m, "floor", domain=k)
    floor[k] = smallest >= level * EQUAL * gp.Ord(k)

    total = gp.Sum(i, u[i])
    powers = gp.Sum(i, gp.math.rpower(u[i] / EQUAL, p))
    linear, smooth = {"problem": "LP", "sense": "max"}, {"problem": "NLP"}
    benefit = gp.Model(m, "benefit", equations=[budget], objective=total, **linear)
    floors = gp.Model(m, "floors", equations=[budget, shortage, floor], objective=total, **linear)
    gini = gp.Model(m, "gini", equations=[budget, shortage], objective=gp.Sum(k, smallest) + offset * total, **linear)
    logs = gp.Sum(i, gp.math.log(u[i])) / size
    nash = gp.Model(m, "nash", equations=[budget], sense="max", objective=logs, **smooth)
    high = gp.Model(m, "high", equations=[budget], sense="max", objective=powers, **smooth)
    low = gp.Model(m, "low", equations=[budget], sense="min", objective=powers, **smooth)

    def optimum(model):
        if model.problem == "LP":
            u.lo[i] = 0
            model.solve()
            assert model.status == gp.ModelStatus.OptimalGlobal
        else:
            u.lo[i] = 1e-4
            u.l[i] = EQUAL
            model.solve(solver="CONOPT")
            assert model.status == gp.ModelStatus.OptimalLocal  # convex
        return model.objective_value

    def power_mean(exponent):
        p[...] = exponent
        return EQUAL * optimum(high if exponent > 0 else low) ** (1 / exponent)

    def with_floors(value):
        level[...] = value
        return optimum(floors)

    def gini_welfare(value):
        offset[...] = value
        return optimum(gini)

    out = {
        "objectives": [
            optimum(benefit),
            float(np.exp(optimum(nash))),
            power_mean(0.5),
            gini_welfare(0),
            with_floors(0.5),
        ],
        "floors": [with_floors(value) for value in np.linspace(0, 1, 11)],
        "powers": [power_mean(value) for value in (0.9, 0.5, 0.25, -0.5, -1, -3, -10)],
        "offsets": [gini_welfare(value) for value in (0, 2, 4, 6, 6.5, 8)],
    }
    level[...] = 1.2
    floors.solve()
    out["infeasible"] = floors.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)
    return out


if __name__ == "__main__":
    print(solve())
