"""Placement of guards against a smuggler in a network (notebooks/WWW/interdiction.ipynb).

The smuggler's most reliable path is a linear program; its dual enters the two placement problems. The upstream second
reweighting round is solved too, but its result depends on which optimum the first round returns.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_interdiction.npz")


def network(m, incidence, balance):
    n = gp.Set(m, "n", records=range(incidence.shape[0]), description="nodes")
    e = gp.Set(m, "e", records=range(incidence.shape[1]), description="edges")
    a = gp.Parameter(m, "a", domain=[n, e], records=incidence)
    b = gp.Parameter(m, "b", domain=n, records=balance)
    return n, e, a, b


def optimum(model):
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def resources():
    """Path before and after a budget is spread over the edges to make them less reliable."""
    m = gp.Container()
    n, e, a, b = network(m, DATA["A"], DATA["b"])
    risk = gp.Parameter(m, "risk", domain=e, records=DATA["a"])
    pair = gp.Set(m, "pair", records=range(DATA["B"].shape[0]), description="two directions of an edge")
    same = gp.Parameter(m, "same", domain=[pair, e], records=DATA["B"])
    log_p = gp.Parameter(m, "log_p", domain=e, description="logarithm of the evasion probability")
    log_p[e] = -risk[e]
    x = gp.Variable(m, "x", type="positive", domain=e, description="path")
    x.up[e] = 1
    flow = gp.Equation(m, "flow", domain=n)
    flow[n] = gp.Sum(e, a[n, e] * x[e]) == b[n]
    path = gp.Model(m, "path", equations=[flow], problem="LP", sense="max", objective=gp.Sum(e, log_p[e] * x[e]))
    before = optimum(path)

    nu = gp.Variable(m, "nu", domain=n)
    r = gp.Variable(m, "r", type="positive", domain=e, description="resources on an edge")
    r.up[e] = 5
    dual = gp.Equation(m, "dual", domain=e)
    dual[e] = gp.Sum(n, a[n, e] * nu[n]) >= -risk[e] * r[e]
    budget, equal = gp.Equation(m, "budget"), gp.Equation(m, "equal", domain=pair)
    budget[...] = gp.Sum(e, r[e]) == gp.Card(e)
    equal[pair] = gp.Sum(e, same[pair, e] * r[e]) == 0
    allocate = gp.Model(
        m,
        "allocate",
        equations=[dual, budget, equal],
        problem="LP",
        sense="min",
        objective=gp.Sum(n, b[n] * nu[n]),
    )
    allocation = optimum(allocate)
    log_p[e] = -risk[e] * r.l[e]
    return {"path": before, "allocation": allocation, "path_after": optimum(path)}


def guards():
    """Ten guards on the nodes of a grid with buildings; reweighting makes the relaxed choice sparse."""
    m = gp.Container()
    n, e, a, b = network(m, DATA["A2"], DATA["b2"])
    g = gp.Set(m, "g", records=range(DATA["effect"].shape[1]), description="possible guard positions")
    effect = gp.Parameter(m, "effect", domain=[e, g], records=DATA["effect"])
    weight = gp.Parameter(m, "weight", domain=g)
    weight[g] = 1
    nu = gp.Variable(m, "nu", domain=n)
    r = gp.Variable(m, "r", type="positive", domain=g)
    r.up[g] = 1
    dual, count = gp.Equation(m, "dual", domain=e), gp.Equation(m, "count")
    dual[e] = gp.Sum(n, a[n, e] * nu[n]) >= gp.Sum(g, effect[e, g] * r[g])
    count[...] = gp.Sum(g, r[g]) == 10
    objective = gp.Sum(n, b[n] * nu[n]) / 100 + gp.Sum(g, weight[g] * r[g])
    place = gp.Model(m, "place", equations=[dual, count], problem="LP", sense="min", objective=objective)
    first = optimum(place)
    weight[g] = 1 / (0.1 + r.l[g])
    optimum(place)
    return {"guards": first, "chosen": np.flatnonzero(r.toDense() > 0.5).tolist()}


def solve():
    return resources() | guards()


if __name__ == "__main__":
    print(solve())
