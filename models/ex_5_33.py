"""L1 norm of a perturbed affine function, exercise 5.33 of Boyd and Vandenberghe (ex_5_33.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "ex_5_33.npz")


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(6))
    j = gp.Set(m, "j", records=range(3))
    a = gp.Parameter(m, "a", domain=[i, j], records=DATA["A"])
    b = gp.Parameter(m, "b", domain=i, records=DATA["b"])
    d = gp.Parameter(m, "d", domain=i, records=DATA["d"])
    epsilon = gp.Parameter(m, "epsilon")
    x = gp.Variable(m, "x", domain=j)
    plus = gp.Variable(m, "plus", type="positive", domain=i)
    minus = gp.Variable(m, "minus", type="positive", domain=i)
    split = gp.Equation(m, "split", domain=i)
    split[i] = plus[i] - minus[i] == gp.Sum(j, a[i, j] * x[j]) + b[i] + epsilon * d[i]
    model = gp.Model(m, "l1_fit", equations=[split], problem="LP", sense="min", objective=gp.Sum(i, plus[i] + minus[i]))
    objectives = []
    for value in np.linspace(-1, 1, 41):
        epsilon[...] = value
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
