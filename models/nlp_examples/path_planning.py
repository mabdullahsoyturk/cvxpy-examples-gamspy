"""Shortest path around five circular obstacles (nlp_examples/path_planning.ipynb).

The path may pass every obstacle on either side, so there are several local optima. As upstream the first start is the
straight line; further starts are bent and the best result is returned.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_path_planning.npz")
STEPS = 50
START, END = 1.25, 10
STARTS = 30


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(STEPS + 1), description="points of the path")
    d = gp.Set(m, "d", records=["x", "y"])
    k = gp.Set(m, "k", records=[f"o{n}" for n in range(5)], description="obstacles")
    p = gp.Parameter(m, "p", domain=[k, d], records=DATA["p"])
    r = gp.Parameter(m, "r", domain=k, records=DATA["r"])
    x = gp.Variable(m, "x", domain=[t, d])
    x.fx["0", d] = START
    x.fx[str(STEPS), d] = END
    length = gp.Variable(m, "length", type="positive")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[gp.Ord(t) < gp.Card(t)] = gp.Sum(d, gp.math.sqr(x[t.lead(1), d] - x[t, d])) <= gp.math.sqr(
        length / STEPS
    )
    clear = gp.Equation(m, "clear", domain=[t, k])
    clear[t, k] = gp.Sum(d, gp.math.sqr(x[t, d] - p[k, d])) >= gp.math.sqr(r[k])
    model = gp.Model(m, "path", equations=[step, clear], problem="QCP", sense="min", objective=1 * length)

    share = (gp.Ord(t) - 1) / STEPS
    bend = gp.Parameter(m, "bend", domain=d)
    values = []
    for _ in range(STARTS):
        inner = (gp.Ord(t) > 1) & (gp.Ord(t) < gp.Card(t))
        x.l[t, d].where[inner] = START + (END - START) * share + bend[d] * gp.math.sin(np.pi * share)
        length.l[...] = 14
        model.solve(solver="CONOPT")
        if model.status == gp.ModelStatus.OptimalLocal:
            values.append(model.objective_value)
        bend[d] = gp.math.uniform(-4, 4)
    return {"objective": min(values), "distinct_optima": len({round(v, 4) for v in values})}


if __name__ == "__main__":
    print(solve())
