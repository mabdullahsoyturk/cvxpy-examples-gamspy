"""Nonnegative factorization of images as one NLP (nlp_examples/NMF.ipynb).

25 images of 10 x 10 pixels instead of 100 of 20 x 20. The best of a few local solutions is returned.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_nmf.npz")
RANK = 3
STARTS = 4


def solve():
    A = DATA["A"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]), description="pixels")
    j = gp.Set(m, "j", records=range(A.shape[1]), description="images")
    k = gp.Set(m, "k", records=range(RANK), description="basis images")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    x = gp.Variable(m, "x", type="positive", domain=[i, k])
    y = gp.Variable(m, "y", type="positive", domain=[k, j])
    error = a[i, j] - gp.Sum(k, x[i, k] * y[k, j])
    model = gp.Model(m, "nmf", problem="NLP", sense="min", objective=gp.Sum([i, j], gp.math.sqr(error)))
    values = []
    for _ in range(STARTS):
        x.l[i, k] = gp.math.uniform(0, 1)
        y.l[k, j] = gp.math.uniform(0, 1)
        model.solve(solver="CONOPT")
        if model.status == gp.ModelStatus.OptimalLocal:
            values.append(model.objective_value)
    return {"objective": min(values)}


if __name__ == "__main__":
    print(solve())
