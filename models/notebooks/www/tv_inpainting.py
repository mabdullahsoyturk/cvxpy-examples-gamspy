"""Total variation inpainting of a grey and of a color image (notebooks/WWW/tv_inpainting.ipynb).

Synthetic 24 x 24 images replace the upstream pictures. The gradient of a pixel, over all color channels, enters the
objective with its Euclidean norm, modelled as a second-order cone.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_tv_inpainting.npz")


def total_variation(image, known):
    """Fill the unknown pixels of an image with the shape (rows, columns, channels)."""
    m = gp.Container()
    r = gp.Set(m, "r", records=range(image.shape[0]), description="rows")
    c = gp.Set(m, "c", records=range(image.shape[1]), description="columns")
    k = gp.Set(m, "k", records=range(image.shape[2]), description="channels")
    keep = gp.Parameter(m, "keep", domain=[r, c], records=known)
    value = gp.Parameter(m, "value", domain=[r, c, k], records=image)
    x = gp.Variable(m, "x", domain=[r, c, k])
    x.fx[r, c, k].where[keep[r, c]] = value[r, c, k]
    down, right = gp.Variable(m, "down", domain=[r, c, k]), gp.Variable(m, "right", domain=[r, c, k])
    length = gp.Variable(m, "length", type="positive", domain=[r, c])
    inner = (gp.Ord(r) < gp.Card(r)) & (gp.Ord(c) < gp.Card(c))
    define_down = gp.Equation(m, "define_down", domain=[r, c, k])
    define_down[r, c, k].where[inner] = down[r, c, k] == x[r.lead(1), c, k] - x[r, c, k]
    define_right = gp.Equation(m, "define_right", domain=[r, c, k])
    define_right[r, c, k].where[inner] = right[r, c, k] == x[r, c.lead(1), k] - x[r, c, k]
    cone = gp.Equation(m, "cone", domain=[r, c])
    cone[r, c].where[inner] = gp.math.sqr(length[r, c]) >= gp.Sum(
        k, gp.math.sqr(down[r, c, k]) + gp.math.sqr(right[r, c, k])
    )
    model = gp.Model(
        m,
        "inpainting",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=gp.Sum([r, c], length[r, c].where[inner]),
    )
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-9})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return model.objective_value


def solve():
    grey = total_variation(DATA["grey"][:, :, None], 1 - DATA["damaged"])
    return {"grey": grey, "color": total_variation(DATA["color"], DATA["present"])}


if __name__ == "__main__":
    print(solve())
