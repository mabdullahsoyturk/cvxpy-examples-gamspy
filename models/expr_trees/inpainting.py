"""Total variation inpainting of an image damaged by lines (expr_trees/inpainting.py).

A synthetic 32 x 32 image replaces the photo that upstream loads from SciPy. Only gradients that involve an unknown
pixel enter the objective, each as a second-order cone.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "inpainting.npz")


def solve():
    image, damaged = DATA["image"], DATA["unknown"]
    size = len(image)
    m = gp.Container()
    r = gp.Set(m, "r", records=range(size), description="rows")
    c = gp.Set(m, "c", records=range(size), description="columns")
    known = gp.Parameter(m, "known", domain=[r, c], records=image)
    unknown = gp.Parameter(m, "unknown", domain=[r, c], records=damaged)
    active = gp.Set(m, "active", domain=[r, c], description="pixels whose gradient is not fixed")
    active[r, c] = unknown[r, c] + unknown[r.lead(1), c] + unknown[r, c.lead(1)] > 0

    x = gp.Variable(m, "x", domain=[r, c])
    x.fx[r, c].where[unknown[r, c] == 0] = known[r, c]
    down, right = gp.Variable(m, "down", domain=[r, c]), gp.Variable(m, "right", domain=[r, c])
    length = gp.Variable(m, "length", type="positive", domain=[r, c])
    define_down = gp.Equation(m, "define_down", domain=[r, c])
    define_down[active[r, c]] = down[r, c] == (x[r.lead(1), c] - x[r, c]).where[gp.Ord(r) < size]
    define_right = gp.Equation(m, "define_right", domain=[r, c])
    define_right[active[r, c]] = right[r, c] == (x[r, c.lead(1)] - x[r, c]).where[gp.Ord(c) < size]
    cone = gp.Equation(m, "cone", domain=[r, c])
    cone[active[r, c]] = gp.math.sqr(length[r, c]) >= gp.math.sqr(down[r, c]) + gp.math.sqr(right[r, c])
    model = gp.Model(
        m,
        "inpainting",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=gp.Sum(active[r, c], length[r, c]),
    )
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-9})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
