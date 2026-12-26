"""Maximum flow on an undirected graph (flows/max_flow.py)."""

import gamspy as gp
from _graph import NODES, network


def solve():
    m = gp.Container()
    n, e, incidence, capacity = network(m)
    flow = gp.Variable(m, "flow", domain=e, description="signed flow")
    flow.lo[e] = -capacity[e]
    flow.up[e] = capacity[e]
    total = gp.Variable(m, "total", description="flow from the first to the last node")

    balance = gp.Equation(m, "balance", domain=n)
    first, last = gp.Ord(n) == 1, gp.Ord(n) == NODES
    balance[n] = gp.Sum(e, incidence[n, e] * flow[e]) == total.where[last] - total.where[first]

    model = gp.Model(m, "max_flow", equations=[balance], problem="LP", sense="max", objective=total)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "flow": flow.toDict()}


if __name__ == "__main__":
    print(solve())
