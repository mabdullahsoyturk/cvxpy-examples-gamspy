"""Portfolio with minimum kurtosis (notebooks/WWW/Kurtosis Portfolio.ipynb).

Upstream minimizes the square root of the mean of (y' X y)^2 over the days with the SDP relaxation X >= x x'. The term
y' X y is smallest for X = x x', so the relaxation is exact and the problem is the minimum of sqrt(mean((y' x)^4)), a
convex NLP. The prices are synthetic.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_kurtosis.npz")


def solve():
    Y = DATA["Y"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(Y.shape[0]), description="days")
    i = gp.Set(m, "i", records=range(Y.shape[1]), description="assets")
    y = gp.Parameter(m, "y", domain=[t, i], records=100 * (Y - Y.mean(axis=0)), description="centred returns, percent")
    x = gp.Variable(m, "x", type="positive", domain=i)
    x.l[i] = 1 / gp.Card(i)
    r = gp.Variable(m, "r", domain=t)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    portfolio = gp.Equation(m, "portfolio", domain=t)
    portfolio[t] = r[t] == gp.Sum(i, y[t, i] * x[i])
    fourth = gp.Sum(t, gp.math.power(r[t], 4)) / gp.Card(t)
    model = gp.Model(
        m, "kurtosis", equations=[budget, portfolio], problem="NLP", sense="min", objective=gp.math.sqrt(fourth)
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": 1000 * model.objective_value / 100**2, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
