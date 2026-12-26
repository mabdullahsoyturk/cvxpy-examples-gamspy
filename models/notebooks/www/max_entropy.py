"""Maximum entropy with linear constraints (notebooks/WWW/max_entropy.ipynb)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_max_entropy.npz")


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(20))
    i, k = gp.Set(m, "i", records=range(10)), gp.Set(m, "k", records=range(5))
    a = gp.Parameter(m, "a", domain=[i, j], records=DATA["A"])
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    f = gp.Parameter(m, "f", domain=[k, j], records=DATA["F"])
    g = gp.Parameter(m, "g", domain=k, records=DATA["g"])
    x = gp.Variable(m, "x", type="positive", domain=j)
    x.lo[j] = 1e-9
    x.l[j] = 0.4
    equality, inequality = gp.Equation(m, "equality", domain=i), gp.Equation(m, "inequality", domain=k)
    equality[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    inequality[k] = gp.Sum(j, f[k, j] * x[j]) <= g[k]
    entropy = -gp.Sum(j, x[j] * gp.math.log(x[j]))
    model = gp.Model(m, "entropy", equations=[equality, inequality], problem="NLP", sense="max", objective=entropy)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
