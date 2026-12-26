"""Source location from noisy distances to anchors (nlp_examples/localization.ipynb). Local solution."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_localization.npz")


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(DATA["a"])), description="anchors")
    d = gp.Set(m, "d", records=["x", "y"])
    a = gp.Parameter(m, "a", domain=[i, d], records=DATA["a"])
    rho = gp.Parameter(m, "rho", domain=i, records=DATA["rho"], description="measured distance")
    x = gp.Variable(m, "x", domain=d)
    distance = gp.math.sqrt(gp.Sum(d, gp.math.sqr(x[d] - a[i, d])))
    model = gp.Model(m, "localize", problem="NLP", sense="min", objective=gp.Sum(i, gp.math.sqr(distance - rho[i])))
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
