"""Service and arrival rates of two queues (notebooks/derivatives/queuing_design.ipynb).

Upstream writes a geometric program and differentiates the solution. Here the NLP is solved in the rates, before and
after an increase of all parameters by one percent.
"""

import gamspy as gp

QUEUES = ["one", "two"]
LIMITS = {
    "waiting": [2.5, 3.0],
    "delay": [2.0, 2.0],
    "length": [4.0, 5.0],
    "arrival": [0.5, 0.8],
    "weight": [1.0, 2.0],
}
TOTAL_SERVICE = 3.0


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=QUEUES)
    factor = gp.Parameter(m, "factor", records=1)
    data = {name: gp.Parameter(m, name, domain=i, records=list(zip(QUEUES, values))) for name, values in LIMITS.items()}
    mu, lam = gp.Variable(m, "mu", "positive", domain=i), gp.Variable(m, "lam", "positive", domain=i)
    load = gp.Variable(m, "load", "positive", domain=i, description="service rate over arrival rate")
    mu.lo[i] = 0.01
    lam.lo[i] = 0.01
    load.lo[i] = 1.0001
    mu.l[i] = 1.5
    lam.l[i] = 0.9
    load.l[i] = 1.6
    ratio = gp.Equation(m, "ratio", domain=i)
    ratio[i] = load[i] * lam[i] == mu[i]
    queue = 1 / (load[i] * (load[i] - 1))
    waiting, delay = gp.Equation(m, "max_waiting", domain=i), gp.Equation(m, "max_delay", domain=i)
    waiting[i] = queue / lam[i] + 1 / mu[i] <= factor * data["waiting"][i]
    delay[i] = 1 <= factor * data["delay"][i] * (mu[i] - lam[i])
    length, arrival = gp.Equation(m, "max_length", domain=i), gp.Equation(m, "min_arrival", domain=i)
    length[i] = queue <= factor * data["length"][i]
    arrival[i] = lam[i] >= factor * data["arrival"][i]
    service = gp.Equation(m, "service")
    service[...] = gp.Sum(i, mu[i]) <= factor * TOTAL_SERVICE
    model = gp.Model(
        m,
        "queues",
        equations=m.getEquations(),
        problem="NLP",
        sense="min",
        objective=factor * gp.Sum(i, data["weight"][i] * load[i]),
    )
    result = {}
    for value, suffix in ((1, ""), (1.01, "_after")):
        factor[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # convex in logarithms
        result |= {f"objective{suffix}": model.objective_value}
        result |= {f"mu{suffix}": mu.toDense().tolist(), f"lam{suffix}": lam.toDense().tolist()}
    return result


if __name__ == "__main__":
    print(solve())
