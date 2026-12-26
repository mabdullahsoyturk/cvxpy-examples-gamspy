"""Routing of flows between all pairs of nodes with a fair utility (routing.ipynb).

Only the first problem of the notebook is complete; a second cell draws data for a grid without stating a model.
"""

import gamspy as gp

ARCS = [(0, 1), (3, 4), (1, 2), (2, 3), (4, 2), (4, 0)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="nodes")
    j = gp.Alias(m, "j", i)
    e = gp.Set(m, "e", records=[f"e{k}" for k in range(len(ARCS))], description="arcs with capacity one")
    ends = [(a, f"e{k}", -1) for k, (a, _) in enumerate(ARCS)] + [(b, f"e{k}", 1) for k, (_, b) in enumerate(ARCS)]
    incidence = gp.Parameter(m, "incidence", domain=[i, e], records=ends)
    flow = gp.Variable(m, "flow", type="positive", domain=[j, e], description="flow of commodity j")
    flow.l[j, e] = 0.2
    net = gp.Variable(m, "net", domain=[i, j], description="net flow of commodity j into node i")
    net.lo[i, j].where[gp.Ord(i) != gp.Ord(j)] = 0
    net.l[i, j] = 0.1
    balance = gp.Equation(m, "balance", domain=[i, j])
    balance[i, j] = net[i, j] == gp.Sum(e, incidence[i, e] * flow[j, e])
    capacity = gp.Equation(m, "capacity", domain=e)
    capacity[e] = gp.Sum(j, flow[j, e]) <= 1
    utility = gp.Sum([i, j], gp.math.sqrt(net[i, j]).where[gp.Ord(i) != gp.Ord(j)])
    model = gp.Model(m, "routing", equations=[balance, capacity], problem="NLP", sense="max", objective=utility)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
