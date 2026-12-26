"""Maximum flow when every arc loses five percent of its flow (flows/leaky_edges.py)."""

import gamspy as gp
from _graph import NODES, network

EFFICIENCY = 0.95


def solve():
    m = gp.Container()
    n, e, incidence, capacity = network(m)
    head = gp.Parameter(m, "head", domain=[n, e])
    head[n, e] = gp.math.Max(incidence[n, e], 0)
    tail = gp.Parameter(m, "tail", domain=[n, e])
    tail[n, e] = gp.math.Max(-incidence[n, e], 0)

    forward = gp.Variable(m, "forward", type="positive", domain=e)
    backward = gp.Variable(m, "backward", type="positive", domain=e)
    forward.up[e] = capacity[e]
    backward.up[e] = capacity[e]
    supply = gp.Variable(m, "supply", description="accumulation at the first node")
    arrival = gp.Variable(m, "arrival", description="accumulation at the last node")

    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = (
        gp.Sum(e, head[n, e] * (EFFICIENCY * forward[e] - backward[e]))
        + gp.Sum(e, tail[n, e] * (EFFICIENCY * backward[e] - forward[e]))
        == supply.where[gp.Ord(n) == 1] + arrival.where[gp.Ord(n) == NODES]
    )
    model = gp.Model(m, "leaky", equations=[balance], problem="LP", sense="max", objective=arrival)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "supply": supply.toValue()}


if __name__ == "__main__":
    print(solve())
