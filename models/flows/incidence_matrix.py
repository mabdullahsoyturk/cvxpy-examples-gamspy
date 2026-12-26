"""Maximum flow with an arc in each direction and an arc-node matrix (flows/incidence_matrix.py)."""

import gamspy as gp
from _graph import NODES, network


def solve():
    m = gp.Container()
    n, e, incidence, capacity = network(m)
    d = gp.Set(m, "d", records=["forward", "backward"], description="directions")
    sign = gp.Parameter(m, "sign", domain=d, records=[("forward", 1), ("backward", -1)])
    flow = gp.Variable(m, "flow", type="positive", domain=[e, d])
    flow.up[e, d] = capacity[e]
    source = gp.Variable(m, "source", description="flow entering at the first node")
    sink = gp.Variable(m, "sink", description="flow leaving at the last node")

    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = (
        gp.Sum([e, d], incidence[n, e] * sign[d] * flow[e, d])
        + source.where[gp.Ord(n) == 1]
        - sink.where[gp.Ord(n) == NODES]
        == 0
    )
    model = gp.Model(m, "incidence_flow", equations=[balance], problem="LP", sense="max", objective=source)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "sink": sink.toValue()}


if __name__ == "__main__":
    print(solve())
