"""Support vector machine with at most six features (extensions/feature_selection.py).

Also "Non-Convex Extensions.ipynb". Upstream runs an ADMM heuristic; here the cardinality limit is modelled with
binary variables. The zero vector costs at most 8, so no weight can exceed 8.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "feature_selection.npz")
FEATURES = 6
GAMMA = 0.1
BIG = 8


def solve():
    sample = DATA["sample"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(sample.shape[0]), description="samples")
    j = gp.Set(m, "j", records=range(sample.shape[1]), description="features")
    x = gp.Parameter(m, "x", domain=[i, j], records=sample)
    y = gp.Parameter(m, "y", domain=i, records=DATA["label"])
    a = gp.Variable(m, "a", domain=j)
    b = gp.Variable(m, "b")
    use = gp.Variable(m, "use", type="binary", domain=j)
    slack = gp.Variable(m, "slack", type="positive", domain=i)
    length = gp.Variable(m, "length", type="positive", description="norm of a")
    hinge = gp.Equation(m, "hinge", domain=i)
    hinge[i] = slack[i] >= 1 - y[i] * (gp.Sum(j, x[i, j] * a[j]) - b)
    cone = gp.Equation(m, "cone")
    cone[...] = gp.math.sqr(length) >= gp.Sum(j, gp.math.sqr(a[j]))
    above, below = gp.Equation(m, "above", domain=j), gp.Equation(m, "below", domain=j)
    above[j] = a[j] <= BIG * use[j]
    below[j] = a[j] >= -BIG * use[j]
    count = gp.Equation(m, "count")
    count[...] = gp.Sum(j, use[j]) <= FEATURES
    model = gp.Model(
        m,
        "svm",
        equations=m.getEquations(),
        problem="MIQCP",
        sense="min",
        objective=length + GAMMA * gp.Sum(i, slack[i]),
    )
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "a": a.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
