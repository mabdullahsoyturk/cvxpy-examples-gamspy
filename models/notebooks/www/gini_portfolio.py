"""Gini mean difference portfolio in three linear formulations (notebooks/WWW/Gini Portfolio.ipynb).

100 periods and 20 assets instead of 200 to 1000 and 100.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_gini.npz")


def solve():
    Y = DATA["Y"]
    periods = len(Y)
    m = gp.Container()
    t = gp.Set(m, "t", records=range(periods), description="periods")
    s = gp.Alias(m, "s", t)
    i = gp.Set(m, "i", records=range(Y.shape[1]), description="assets")
    ret = gp.Parameter(m, "ret", domain=[t, i], records=1000 * Y)
    w = gp.Variable(m, "w", type="positive", domain=i)
    y = gp.Variable(m, "y", domain=t, description="portfolio return")
    d = gp.Variable(m, "d", type="positive", domain=[s, t], description="absolute difference of two returns")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    portfolio = gp.Equation(m, "portfolio", domain=t)
    portfolio[t] = y[t] == gp.Sum(i, ret[t, i] * w[i])
    pair = gp.Ord(s) < gp.Ord(t)
    mean_difference = gp.Sum([s, t], d[s, t].where[pair]) / (periods * (periods - 1))

    up, down = gp.Equation(m, "up", domain=[s, t]), gp.Equation(m, "down", domain=[s, t])
    up[s, t].where[pair] = d[s, t] >= gp.Sum(i, (ret[t, i] - ret[s, i]) * w[i])
    down[s, t].where[pair] = d[s, t] >= gp.Sum(i, (ret[s, i] - ret[t, i]) * w[i])
    up_y, down_y = gp.Equation(m, "up_y", domain=[s, t]), gp.Equation(m, "down_y", domain=[s, t])
    up_y[s, t].where[pair] = d[s, t] >= y[t] - y[s]
    down_y[s, t].where[pair] = d[s, t] >= y[s] - y[t]

    # ordered weighted average: the dual of the assignment of ranks to returns
    rank = gp.Parameter(m, "rank", domain=s, description="weight of the return with this rank")
    rank[s] = (2 * gp.Ord(s) - 1 - periods) / (periods * (periods - 1))
    a, b = gp.Variable(m, "a", domain=s), gp.Variable(m, "b", domain=t)
    assign = gp.Equation(m, "assign", domain=[s, t])
    assign[s, t] = a[s] + b[t] >= rank[s] * y[t]

    pairs = {"problem": "LP", "sense": "min", "objective": mean_difference}
    ranks = {"problem": "LP", "sense": "min", "objective": gp.Sum(s, a[s]) + gp.Sum(t, b[t])}
    models = {
        "Yitzhaki": gp.Model(m, "yitzhaki", equations=[budget, up, down], **pairs),
        "Murray": gp.Model(m, "murray", equations=[budget, portfolio, up_y, down_y], **pairs),
        "Cajas": gp.Model(m, "cajas", equations=[budget, portfolio, assign], **ranks),
    }
    for model in models.values():
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
    return {name: model.objective_value for name, model in models.items()}


if __name__ == "__main__":
    print(solve())
