"""Multi-commodity flow with shared edge capacities (flows/commodity_flow.py).

The five source and sink pairs were drawn by the upstream script (seed 1). As upstream, a node keeps only the
commodity assigned to it last, so commodity 2 has no sink: node 15 is also the sink of commodity 3.

The upstream edges have a sign error: both end nodes receive the same signed flow, so an edge creates flow instead
of moving it. "objective" reproduces that model; "objective_conserving" uses edges that conserve the flow.
"""

import gamspy as gp
from _graph import network

PAIRS = [(4, 18), (2, 8), (3, 15), (14, 15), (12, 6)]


def solve():
    m = gp.Container()
    n, e, incidence, capacity = network(m)
    k = gp.Set(m, "k", records=range(len(PAIRS)), description="commodities")
    assigned = {}
    for c, (source, sink) in enumerate(PAIRS):
        assigned[source] = c
        assigned[sink] = c
    terminal = gp.Set(m, "terminal", domain=[n, k], records=list(assigned.items()), description="open nodes")
    visits = gp.Parameter(m, "visits", domain=n, description="how often a node is listed as a sink")
    visits.setRecords([(node, sum(sink == node for _, sink in PAIRS)) for node in {sink for _, sink in PAIRS}])

    effect = gp.Parameter(m, "effect", domain=[n, e], description="effect of the flow on the node")
    plus = gp.Variable(m, "plus", type="positive", domain=[e, k], description="flow along the edge")
    minus = gp.Variable(m, "minus", type="positive", domain=[e, k], description="flow against the edge")
    gain = gp.Variable(m, "gain", domain=[n, k], description="accumulation")

    balance = gp.Equation(m, "balance", domain=[n, k])
    balance[n, k] = gp.Sum(e, effect[n, e] * (plus[e, k] - minus[e, k])) == gain[n, k].where[terminal[n, k]]
    share = gp.Equation(m, "share", domain=e)
    share[e] = gp.Sum(k, plus[e, k] + minus[e, k]) <= capacity[e]

    model = gp.Model(
        m,
        "commodities",
        equations=[balance, share],
        problem="LP",
        sense="max",
        objective=gp.Sum(terminal[n, k], visits[n] * gain[n, k]),
    )
    effect[n, e] = gp.math.abs(incidence[n, e])
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    upstream = model.objective_value
    effect[n, e] = incidence[n, e]
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": upstream, "objective_conserving": model.objective_value}


if __name__ == "__main__":
    print(solve())
