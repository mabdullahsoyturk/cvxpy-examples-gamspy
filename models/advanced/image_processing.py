"""Image reconstruction from thresholded gradients with a black border (advanced/image_processing.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "image_processing.npz")


def solve():
    size = len(DATA["gradx"])
    m = gp.Container()
    r = gp.Set(m, "r", records=range(size), description="rows")
    c = gp.Set(m, "c", records=range(size), description="columns")
    gx = gp.Parameter(m, "gx", domain=[r, c], records=DATA["gradx"])
    gy = gp.Parameter(m, "gy", domain=[r, c], records=DATA["grady"])
    inner_r = (gp.Ord(r) > 1) & (gp.Ord(r) < size)
    inner_c = (gp.Ord(c) > 1) & (gp.Ord(c) < size)
    pixel = gp.Variable(m, "pixel", domain=[r, c])
    pixel.fx[r, c].where[~(inner_r & inner_c)] = 0
    vertical = gp.Sum([r, c], gp.math.sqr((pixel[r.lead(1), c] - pixel[r.lag(1), c]).where[inner_r] - gx[r, c]))
    horizontal = gp.Sum([r, c], gp.math.sqr((pixel[r, c.lead(1)] - pixel[r, c.lag(1)]).where[inner_c] - gy[r, c]))
    model = gp.Model(m, "denoise", problem="QCP", sense="min", objective=vertical + horizontal)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
