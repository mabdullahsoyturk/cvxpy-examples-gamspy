"""Power and bandwidth in a Gaussian channel (notebooks/WWW/optimal_power_gaussian_channel_BV4.62.ipynb)."""

import gamspy as gp

RECEIVERS = 5
POWER, BANDWIDTH = 0.5, 1


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(RECEIVERS), description="receivers")
    alpha = gp.Parameter(m, "alpha", domain=i)
    alpha[i] = (gp.Ord(i) + 9) / RECEIVERS
    beta = gp.Parameter(m, "beta", domain=i)
    beta[i] = (gp.Ord(i) + 9) / RECEIVERS
    p = gp.Variable(m, "p", type="positive", domain=i, description="power")
    w = gp.Variable(m, "w", type="positive", domain=i, description="bandwidth")
    w.lo[i] = 1e-9
    w.l[i] = BANDWIDTH / RECEIVERS
    p.l[i] = POWER / RECEIVERS
    total_p, total_w = gp.Equation(m, "total_p"), gp.Equation(m, "total_w")
    total_p[...] = gp.Sum(i, p[i]) == POWER
    total_w[...] = gp.Sum(i, w[i]) == BANDWIDTH
    rate = gp.Sum(i, alpha[i] * w[i] * gp.math.log(1 + beta[i] * p[i] / w[i]))
    model = gp.Model(m, "rate", equations=[total_p, total_w], problem="NLP", sense="max", objective=rate)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
