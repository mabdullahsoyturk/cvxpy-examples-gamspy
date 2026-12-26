"""Portfolio with target risk contributions per sector (nlp_examples/portfolio_construction.ipynb).

The data is synthetic, 30 assets in five sectors. Local solution.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_portfolio.npz")
TARGET = [0.3, 0.25, 0.2, 0.15, 0.1]
TOLERANCE = 0.1


def solve():
    mean, cov, sector = 1e4 * DATA["mu"], 1e4 * DATA["sigma"], DATA["sector"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(mean)), description="assets")
    j = gp.Alias(m, "j", i)
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(5)], description="sectors")
    member = gp.Set(m, "member", domain=[s, i], records=[(f"s{k}", a) for a, k in enumerate(sector)])
    mu = gp.Parameter(m, "mu", domain=i, records=mean)
    sigma = gp.Parameter(m, "sigma", domain=[i, j], records=cov)
    target = gp.Parameter(m, "target", domain=s, records=np.array(TARGET))
    w = gp.Variable(m, "w", type="positive", domain=i)
    w.l[i] = 1 / gp.Card(i)
    marginal = gp.Variable(m, "marginal", domain=i)
    risk = gp.Variable(m, "risk", description="variance")
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    define_marginal = gp.Equation(m, "define_marginal", domain=i)
    define_marginal[i] = marginal[i] == gp.Sum(j, sigma[i, j] * w[j])
    define_risk = gp.Equation(m, "define_risk")
    define_risk[...] = risk == gp.Sum(i, w[i] * marginal[i])
    share = gp.Sum(member[s, i], w[i] * marginal[i])
    high, low = gp.Equation(m, "high", domain=s), gp.Equation(m, "low", domain=s)
    high[s] = share <= (1 + TOLERANCE) * target[s] * risk
    low[s] = share >= (1 - TOLERANCE) * target[s] * risk
    model = gp.Model(
        m,
        "risk_parity",
        equations=m.getEquations(),
        problem="NLP",
        sense="max",
        objective=gp.Sum(i, mu[i] * w[i]) - risk,
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value / 1e4, "w": w.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
