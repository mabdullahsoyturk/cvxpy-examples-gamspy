"""Packing of five circles into the smallest square around the origin (nlp_examples/circle_packing.ipynb).

The first five of the ten radii of upstream; with ten circles the best known value depends on the luck of the starts.

The problem has many local optima; it is solved from random starts and the best result is returned.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_circle_packing.npz")
STARTS = 100


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(DATA["radius"])), description="circles")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=["x", "y"])
    radius = gp.Parameter(m, "radius", domain=i, records=DATA["radius"])
    center = gp.Variable(m, "center", domain=[i, d])
    half = gp.Variable(m, "half", description="half of the side length")
    apart = gp.Equation(m, "apart", domain=[i, j])
    apart[i, j].where[gp.Ord(i) < gp.Ord(j)] = gp.Sum(d, gp.math.sqr(center[i, d] - center[j, d])) >= gp.math.sqr(
        radius[i] + radius[j]
    )
    right, left = gp.Equation(m, "right", domain=[i, d]), gp.Equation(m, "left", domain=[i, d])
    right[i, d] = center[i, d] + radius[i] <= half
    left[i, d] = radius[i] - center[i, d] <= half
    model = gp.Model(m, "packing", equations=[apart, right, left], problem="QCP", sense="min", objective=1 * half)
    values = []
    for _ in range(STARTS):
        center.l[i, d] = gp.math.uniform(-5, 5)
        half.l[...] = 10
        model.solve(solver="CONOPT")
        if model.status == gp.ModelStatus.OptimalLocal:
            values.append(model.objective_value)
    return {"objective": min(values), "distinct_optima": len({round(v, 4) for v in values})}


if __name__ == "__main__":
    print(solve())
