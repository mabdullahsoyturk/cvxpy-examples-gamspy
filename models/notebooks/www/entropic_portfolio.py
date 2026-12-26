"""Portfolios with the entropic value and drawdown at risk (notebooks/WWW/Entropic Portfolio.ipynb).

The exponential cones are replaced by the equivalent smooth form z * log(sum(exp(loss / z)) / (alpha * T)). The prices
are synthetic.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_entropic.npz")
ALPHA = 0.05


def solve():
    Y = 100 * DATA["Y"]  # percent
    m = gp.Container()
    t = gp.Set(m, "t", records=range(Y.shape[0]), description="days")
    i = gp.Set(m, "i", records=range(Y.shape[1]), description="assets")
    ret = gp.Parameter(m, "ret", domain=[t, i], records=Y)
    nav = gp.Parameter(m, "nav", domain=[t, i], records=np.cumsum(Y, axis=0) / 100, description="cumulative return")
    mu = gp.Parameter(m, "mu", domain=i, records=Y.mean(axis=0) / 100)

    w = gp.Variable(m, "w", type="positive", domain=i)
    w.l[i] = 1 / gp.Card(i)
    loss = gp.Variable(m, "loss", domain=t)
    z = gp.Variable(m, "z", type="positive")
    z.lo[...] = 1e-3
    z.l[...] = 1
    risk = z * gp.math.log(gp.Sum(t, gp.math.exp(loss[t] / z)) / (ALPHA * gp.Card(t)))

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    define_loss = gp.Equation(m, "define_loss", domain=t)
    define_loss[t] = loss[t] == -gp.Sum(i, ret[t, i] * w[i])
    evar = gp.Model(m, "evar", equations=[budget, define_loss], problem="NLP", sense="min", objective=risk)
    evar.solve(solver="CONOPT")
    assert evar.status == gp.ModelStatus.OptimalLocal  # convex

    # largest ratio of return to drawdown risk: scale the weights to a mean return of one and minimize the risk
    peak = gp.Variable(m, "peak", type="positive", domain=t, description="running maximum of the net asset value")
    scale = gp.Equation(m, "scale")
    scale[...] = gp.Sum(i, mu[i] * w[i]) == 1
    above, rising = gp.Equation(m, "above", domain=t), gp.Equation(m, "rising", domain=t)
    above[t] = peak[t] >= gp.Sum(i, nav[t, i] * w[i])
    rising[t].where[gp.Ord(t) > 1] = peak[t] >= peak[t.lag(1)]
    drawdown = gp.Equation(m, "drawdown", domain=t)
    drawdown[t] = loss[t] == peak[t] - gp.Sum(i, nav[t, i] * w[i])
    edar = gp.Model(
        m,
        "edar",
        equations=[scale, above, rising, drawdown],
        problem="NLP",
        sense="min",
        objective=risk,
    )
    w.l[i] = 100 / float(Y.mean(axis=0).sum())
    z.l[...] = 100
    edar.solve(solver="CONOPT")
    assert edar.status == gp.ModelStatus.OptimalLocal  # convex
    return {"evar": evar.objective_value / 100, "edar_ratio": edar.objective_value}


if __name__ == "__main__":
    print(solve())
