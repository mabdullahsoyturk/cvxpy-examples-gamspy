"""Minimum cost multi-commodity flow (MMCF.ipynb).

The instance is generated, because the files read by the notebook are not in the upstream repository.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "mmcf.npz")


def solve():
    arcs, single, pointer = DATA["arcs"], DATA["single"], DATA["pointer"]
    m = gp.Container()
    n = gp.Set(m, "n", records=range(DATA["supply"].shape[0]), description="nodes")
    a = gp.Set(m, "a", records=[f"a{k}" for k in range(len(arcs))], description="arcs")
    k = gp.Set(m, "k", records=[f"k{c}" for c in range(DATA["supply"].shape[1])], description="commodities")
    g = gp.Set(m, "g", records=[f"g{c}" for c in range(1, len(DATA["mutual"]) + 1)], description="joint capacities")
    leaves = gp.Set(m, "leaves", domain=[n, a], records=[(i, f"a{e}") for e, (i, _) in enumerate(arcs)])
    enters = gp.Set(m, "enters", domain=[n, a], records=[(j, f"a{e}") for e, (_, j) in enumerate(arcs)])
    shares = gp.Set(m, "shares", domain=[g, a], records=[(f"g{c}", f"a{e}") for e, c in enumerate(pointer) if c])
    supply = gp.Parameter(m, "supply", domain=[n, k], records=DATA["supply"])
    cost = gp.Parameter(m, "cost", domain=[a, k], records=DATA["cost"])
    limit = gp.Parameter(m, "limit", domain=[a, k], records=single, description="own capacity, -1 for none")
    joint = gp.Parameter(m, "joint", domain=g, records=DATA["mutual"])
    x = gp.Variable(m, "x", type="positive", domain=[a, k])
    x.up[a, k].where[limit[a, k] >= 0] = limit[a, k]
    balance = gp.Equation(m, "balance", domain=[n, k])
    balance[n, k] = gp.Sum(leaves[n, a], x[a, k]) - gp.Sum(enters[n, a], x[a, k]) == supply[n, k]
    capacity = gp.Equation(m, "capacity", domain=g)
    capacity[g] = gp.Sum([shares[g, a], k], x[a, k]) <= joint[g]
    model = gp.Model(
        m,
        "mmcf",
        equations=[balance, capacity],
        problem="LP",
        sense="min",
        objective=gp.Sum([a, k], cost[a, k] * x[a, k]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
