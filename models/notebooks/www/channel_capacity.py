"""Capacity of a discrete memoryless channel, exercise 4.57 (notebooks/WWW/Channel_capacity_BV4.57.ipynb)."""

import gamspy as gp
import numpy as np

P = np.array([[0.75, 0.25], [0.25, 0.75]])


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(2), description="output symbols")
    j = gp.Set(m, "j", records=range(2), description="input symbols")
    p = gp.Parameter(m, "p", domain=[i, j], records=P)
    x = gp.Variable(m, "x", type="positive", domain=j, description="input distribution")
    x.l[j] = gp.Ord(j) / 3
    y = gp.Variable(m, "y", type="positive", domain=i, description="output distribution")
    y.lo[i] = 1e-9
    y.l[i] = 0.5
    output = gp.Equation(m, "output", domain=i)
    output[i] = y[i] == gp.Sum(j, p[i, j] * x[j])
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(j, x[j]) == 1
    information = gp.Sum([i, j], x[j] * p[i, j] * gp.math.log2(p[i, j])) - gp.Sum(i, y[i] * gp.math.log2(y[i]))
    model = gp.Model(m, "capacity", equations=[output, total], problem="NLP", sense="max", objective=information)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
