"""Fastest mixing Markov chain on four small graphs (fmmc.py).

The spectral norm of P - 11'/n is the smallest s for which s I + (P - 11'/n) and s I - (P - 11'/n) are positive
semidefinite. Both matrices are written as L L' and the resulting NLP is solved locally.
"""

import gamspy as gp
from _psd import gram

GRAPHS = {
    "line": (4, [(0, 1), (1, 2), (2, 3)]),
    "triangle and one edge": (4, [(0, 1), (1, 2), (1, 3), (2, 3)]),
    "bipartite 2+3": (5, [(0, 1), (0, 3), (0, 4), (1, 2), (2, 3), (2, 4)]),
    "square and centre": (5, [(0, 1), (0, 2), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]),
}


def fastest_chain(size, edges):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(size), description="nodes")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    edge = gp.Set(
        m, "edge", domain=[i, j], records=[*edges, *((b, a) for a, b in edges), *((v, v) for v in range(size))]
    )
    p = gp.Variable(m, "p", type="positive", domain=[i, j], description="transition probabilities")
    p.fx[i, j].where[~edge[i, j]] = 0
    p.l[edge[i, j]] = 1 / gp.Sum(k.where[edge[i, k]], 1)
    s = gp.Variable(m, "s", description="second largest eigenvalue modulus")
    s.l[...] = 1

    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, p[i, j]) == 1
    symmetric = gp.Equation(m, "symmetric", domain=[i, j])
    symmetric[i, j].where[gp.Ord(i) < gp.Ord(j)] = p[i, j] == p[j, i]
    identity = gp.Number(1).where[gp.Ord(i) == gp.Ord(j)]
    lower = gp.Ord(i) >= gp.Ord(j)
    above, below = gp.Equation(m, "above", domain=[i, j]), gp.Equation(m, "below", domain=[i, j])
    above[i, j].where[lower] = s * identity - p[i, j] + 1 / size == gram(m, "upper_factor", i, j, k)
    below[i, j].where[lower] = s * identity + p[i, j] - 1 / size == gram(m, "lower_factor", i, j, k)
    model = gp.Model(m, "mixing", equations=m.getEquations(), problem="NLP", sense="min", objective=1 * s)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return model.objective_value


def solve():
    return {"objectives": [fastest_chain(*graph) for graph in GRAPHS.values()]}


if __name__ == "__main__":
    print(solve())
