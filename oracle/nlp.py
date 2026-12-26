"""Reference values for nlp_examples/, computed with Pyomo and IPOPT.

python oracle/nlp.py <checkout of cvxpy/examples> [function ...]

The CVXPY version of these examples needs its optional NLP interface, so the models are written again in Pyomo. The
environment variable IPOPT gives the path of the solver if it is not on the PATH.
"""

import os

import cvxpy as cp
import numpy as np
import pyomo.environ as pyo
from _common import data, record, run, save

FOLDER = "nlp_examples"


def ipopt(model):
    solver = pyo.SolverFactory("ipopt", executable=os.environ.get("IPOPT", "ipopt"))
    solver.options.update({"tol": 1e-10, "max_iter": 5000, "print_level": 0})
    result = solver.solve(model, load_solutions=False)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        return np.inf
    model.solutions.load_from(result)
    return pyo.value(model.obj)


def convex_looking():
    ns, _ = run(f"{FOLDER}/chemical_equilibrium.ipynb", until="prob.solve", upto=1)
    c, A, b = ns["c"], ns["A"], ns["b"]
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(10), bounds=(1e-12, None), initialize=0.1)
    m.mass = pyo.Constraint(range(3), rule=lambda m, i: sum(A[i, j] * m.x[j] for j in range(10)) == b[i])
    m.obj = pyo.Objective(
        expr=sum(m.x[j] * (c[j] + pyo.log(m.x[j] / sum(m.x[k] for k in range(10)))) for j in range(10))
    )
    record(
        f"{FOLDER}/chemical_equilibrium",
        f"{FOLDER}/chemical_equilibrium.ipynb",
        "derived",
        {"objective": ipopt(m), "total": sum(m.x[j]() for j in range(10))},
        rtol=1e-5,
        note="Pyomo and IPOPT; the saved notebook output is -47.7611 with 1.6384 moles in total.",
    )

    ns, _ = run(f"{FOLDER}/localization.ipynb", upto=2)
    a, rho = ns["a"], ns["rho"]
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(2), initialize=0)
    m.obj = pyo.Objective(
        expr=sum(
            (pyo.sqrt(sum((m.x[d] - a[i, d]) ** 2 for d in range(2)) + 1e-14) - rho[i]) ** 2 for i in range(len(a))
        )
    )
    data("nlp_localization", a=a, rho=rho)
    record(
        f"{FOLDER}/localization",
        f"{FOLDER}/localization.ipynb",
        "derived",
        {"objective": ipopt(m), "x": [m.x[0](), m.x[1]()]},
        rtol=1e-5,
        note="Pyomo and IPOPT from the origin; local.",
    )

    from util_power_flow import create_admittance_matrices

    G0, B0, G_sh, B_sh = create_admittance_matrices()
    G, B, n = G0 + G_sh, B0 + B_sh, range(9)
    p_min, p_max, q_min, q_max = np.zeros((4, 9))
    p_min[:3], p_max[:3], q_min[:3] = 10, [250, 300, 270], -5
    p_min[[4, 6, 8]] = p_max[[4, 6, 8]] = [-54, -60, -75]
    q_min[[4, 6, 8]] = q_max[[4, 6, 8]] = [-18, -21, -30]
    m = pyo.ConcreteModel()
    m.v, m.t = pyo.Var(n, bounds=(0.9, 1.1), initialize=1), pyo.Var(n, initialize=0)
    m.p = pyo.Var(n, bounds=lambda m, i: (p_min[i], p_max[i]))
    m.q = pyo.Var(n, bounds=lambda m, i: (q_min[i], q_max[i]))
    m.t[0].fix(0)
    m.real_power = pyo.Constraint(
        n,
        rule=lambda m, i: (
            m.p[i]
            == sum(
                m.v[i] * m.v[j] * (G[i, j] * pyo.cos(m.t[i] - m.t[j]) + B[i, j] * pyo.sin(m.t[i] - m.t[j])) for j in n
            )
        ),
    )
    m.reactive_power = pyo.Constraint(
        n,
        rule=lambda m, i: (
            m.q[i]
            == sum(
                m.v[i] * m.v[j] * (G[i, j] * pyo.sin(m.t[i] - m.t[j]) - B[i, j] * pyo.cos(m.t[i] - m.t[j])) for j in n
            )
        ),
    )
    m.obj = pyo.Objective(
        expr=0.11 * m.p[0] ** 2
        + 5 * m.p[0]
        + 150
        + 0.085 * m.p[1] ** 2
        + 1.2 * m.p[1]
        + 600
        + 0.1225 * m.p[2] ** 2
        + m.p[2]
        + 335
    )
    values, rng = [ipopt(m)], np.random.default_rng(0)
    for _ in range(40):
        for i in n:
            m.v[i] = rng.uniform(0.9, 1.1)
            if i:
                m.t[i] = rng.uniform(-0.5, 0.5)
        values.append(ipopt(m))
    data("nlp_power_flow", G=G, B=B)
    record(
        f"{FOLDER}/power_flow",
        f"{FOLDER}/power_flow.ipynb",
        "derived",
        {"objective": min(values)},
        rtol=1e-5,
        note="Best of 41 starts with Pyomo and IPOPT; the flows printed by the notebook give the same cost. Other "
        "local optima are 3398.033 and 4246.485.",
    )

    rng = np.random.default_rng(11)
    sectors = np.repeat(np.arange(5), 6)
    returns = (
        0.006 * rng.standard_normal((750, 1))
        + 0.007 * rng.standard_normal((750, 5))[:, sectors]
        + 0.012 * rng.standard_normal((750, 30))
        + rng.uniform(0, 0.0012, 30)
    )
    sigma = np.cov(returns.T)
    sigma = 0.8 * sigma + 0.2 * np.trace(sigma) / 30 * np.eye(30)
    mu, target, n = returns.mean(axis=0), [0.3, 0.25, 0.2, 0.15, 0.1], range(30)
    m = pyo.ConcreteModel()
    m.w, m.s, m.risk = pyo.Var(n, bounds=(0, None), initialize=1 / 30), pyo.Var(n), pyo.Var()
    m.total = pyo.Constraint(expr=sum(m.w[i] for i in n) == 1)
    m.marginal = pyo.Constraint(n, rule=lambda m, i: m.s[i] == 1e4 * sum(sigma[i, j] * m.w[j] for j in n))
    m.variance = pyo.Constraint(expr=m.risk == sum(m.w[i] * m.s[i] for i in n))
    part = [sum(m.w[i] * m.s[i] for i in n if sectors[i] == k) for k in range(5)]
    m.high = pyo.Constraint(range(5), rule=lambda m, k: part[k] <= 1.1 * target[k] * m.risk)
    m.low = pyo.Constraint(range(5), rule=lambda m, k: part[k] >= 0.9 * target[k] * m.risk)
    m.obj = pyo.Objective(expr=1e4 * sum(mu[i] * m.w[i] for i in n) - m.risk, sense=pyo.maximize)
    data("nlp_portfolio", mu=mu, sigma=sigma, sector=sectors)
    record(
        f"{FOLDER}/portfolio_construction",
        f"{FOLDER}/portfolio_construction.ipynb",
        "derived",
        {"objective": ipopt(m) / 1e4},
        rtol=1e-5,
        atol=1e-9,
        note="Pyomo and IPOPT on synthetic returns of 30 assets in five sectors; the share prices used upstream are "
        "not redistributed. Local.",
    )


def geometry():
    ns, _ = run(
        f"{FOLDER}/circle_packing.ipynb", upto=2, replace=[("from util_circle_packing import plot_circles", "")]
    )
    radius, n = ns["radius"][:5], range(5)
    m = pyo.ConcreteModel()
    m.c, m.half = pyo.Var(n, range(2)), pyo.Var()
    m.apart = pyo.Constraint(
        n,
        n,
        rule=lambda m, i, j: (
            pyo.Constraint.Skip
            if i >= j
            else sum((m.c[i, d] - m.c[j, d]) ** 2 for d in range(2)) >= (radius[i] + radius[j]) ** 2
        ),
    )
    m.right = pyo.Constraint(n, range(2), rule=lambda m, i, d: m.c[i, d] + radius[i] <= m.half)
    m.left = pyo.Constraint(n, range(2), rule=lambda m, i, d: -m.c[i, d] + radius[i] <= m.half)
    m.obj = pyo.Objective(expr=m.half)
    values, rng = [], np.random.default_rng(1)
    for _ in range(300):
        for i in n:
            for d in range(2):
                m.c[i, d] = rng.uniform(-5, 5)
        m.half = 10
        values.append(ipopt(m))
    values = np.sort(values)
    print("circle packing", values[:12])
    data("nlp_circle_packing", radius=radius)
    record(
        f"{FOLDER}/circle_packing",
        f"{FOLDER}/circle_packing.ipynb",
        "derived",
        {"objective": values[0]},
        rtol=1e-5,
        note="Best of 300 random starts with Pyomo and IPOPT on the first five of ten circles. With ten circles "
        "different solvers and starts gave 6.947, 6.948 and 6.981, so no reliable reference value exists.",
    )

    ns, _ = run(f"{FOLDER}/path_planning.ipynb", upto=2)
    p, r, n = ns["p"], ns["r"], 50
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(2), range(n + 1), initialize=lambda m, d, i: 1.25 + 8.75 * i / n)
    m.L = pyo.Var(bounds=(0, None), initialize=12)
    for d in range(2):
        m.x[d, 0].fix(1.25)
        m.x[d, n].fix(10)
    m.step = pyo.Constraint(
        range(n), rule=lambda m, i: sum((m.x[d, i + 1] - m.x[d, i]) ** 2 for d in range(2)) <= (m.L / n) ** 2
    )
    m.free = pyo.Constraint(
        range(1, n), range(5), rule=lambda m, i, k: sum((m.x[d, i] - p[k, d]) ** 2 for d in range(2)) >= r[k] ** 2
    )
    m.obj = pyo.Objective(expr=m.L)
    values, rng = [ipopt(m)], np.random.default_rng(1)
    for _ in range(60):
        bend = rng.uniform(-3, 3, (2, 3)) @ np.sin(np.pi * np.outer([1, 2, 3], np.arange(n + 1) / n))
        for d in range(2):
            for i in range(1, n):
                m.x[d, i] = 1.25 + 8.75 * i / n + bend[d, i]
        m.L = 14
        values.append(ipopt(m))
    print("path", values[0], np.sort(values)[:8])
    data("nlp_path_planning", p=p, r=r)
    record(
        f"{FOLDER}/path_planning",
        f"{FOLDER}/path_planning.ipynb",
        "derived",
        {"objective": min(values)},
        rtol=1e-5,
        note=f"Best of 61 starts with Pyomo and IPOPT; the start on the straight line gives {values[0]:.6f}.",
    )

    n, h, length = 50, 0.1, 0.1
    rng = np.random.RandomState(858)
    start = rng.uniform(0, 1, (n, 2))
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(n + 1), range(3), initialize=0)
    m.u = pyo.Var(range(n), range(2), initialize=lambda m, t, k: start[t, k])
    m.speed = pyo.Constraint(range(n), rule=lambda m, t: (-0.15, m.u[t, 0], 0.6))
    m.steer = pyo.Constraint(range(n), rule=lambda m, t: (-np.pi / 8, m.u[t, 1], np.pi / 8))
    m.accelerate = pyo.Constraint(range(1, n), rule=lambda m, t: (-0.35 * h, m.u[t, 0] - m.u[t - 1, 0], 0.35 * h))
    m.turn = pyo.Constraint(range(1, n), rule=lambda m, t: (-np.pi / 10 * h, m.u[t, 1] - m.u[t - 1, 1], np.pi / 10 * h))
    for k, value in enumerate((0.5, 0.5, -np.pi / 2)):
        m.x[0, k].fix(0)
        m.x[n, k].fix(value)
    m.move = pyo.Constraint(
        range(n),
        range(3),
        rule=lambda m, t, k: (
            m.x[t + 1, k]
            == m.x[t, k] + h * m.u[t, 0] * (pyo.cos(m.x[t, 2]), pyo.sin(m.x[t, 2]), pyo.tan(m.u[t, 1]) / length)[k]
        ),
    )
    m.obj = pyo.Objective(
        expr=sum(m.u[t, k] ** 2 for t in range(n) for k in range(2))
        + 10 * sum((m.u[t, k] - m.u[t - 1, k]) ** 2 for t in range(1, n) for k in range(2))
    )
    values, rng = [ipopt(m)], np.random.default_rng(2)
    for _ in range(40):
        for t in range(n):
            m.u[t, 0], m.u[t, 1] = rng.uniform(-0.15, 0.6), rng.uniform(-0.39, 0.39)
        for t in range(1, n):
            for k in range(3):
                m.x[t, k] = rng.uniform(-1, 1)
        values.append(ipopt(m))
    print("car", values[0], np.sort(values)[:10])
    record(
        f"{FOLDER}/control_of_car",
        f"{FOLDER}/control_of_car.py",
        "derived",
        {"objective": min(values)},
        rtol=1e-5,
        note="Best of 41 starts with Pyomo and IPOPT, most of which give this value. From the upstream start this "
        "Pyomo model does not converge.",
    )


def learning():
    from sklearn.decomposition import NMF

    ns, _ = run(
        f"{FOLDER}/NMF.ipynb",
        upto=3,
        replace=[
            ("n=20, r=5", "n=10, r=3"),
            ("n=20, s=10", "n=10, s=5"),
            ("n=20, s=12", "n=10, s=6"),
            ("n_samples = 100", "n_samples = 25"),
        ],
    )
    A = ns["A"]
    values = []
    for seed in range(20):
        nmf = NMF(3, init="random", random_state=seed, tol=1e-12, max_iter=100000)
        values.append(np.sum((A - nmf.fit_transform(A) @ nmf.components_) ** 2))
    print("nmf", np.sort(values)[:5])
    data("nlp_nmf", A=A)
    record(
        f"{FOLDER}/nmf",
        f"{FOLDER}/NMF.ipynb",
        "derived",
        {"objective": min(values)},
        rtol=1e-5,
        note="scikit-learn, best of 20 starts, on 25 images of 10x10 pixels instead of 100 of 20x20.",
    )

    ns, _ = run(f"{FOLDER}/phase_retrieval.ipynb", upto=2, replace=[("n = 64", "n = 12")])
    data("nlp_phase_retrieval", A_real=ns["A_real"], A_imag=ns["A_imag"], y=ns["y"])
    record(
        f"{FOLDER}/phase_retrieval",
        f"{FOLDER}/phase_retrieval.ipynb",
        "derived",
        {"objective": 0.0},
        atol=1e-4,
        note="The measurements are free of noise, so the smallest deviation is zero. n=12 instead of 64.",
    )

    rng = np.random.default_rng(0)
    trials, l1, half, recovered = [], [], [], []
    for measurements, cardinality in ((80, 30), (70, 30), (60, 34)):
        x0 = np.zeros(100)
        x0[rng.permutation(100)[:cardinality]] = rng.standard_normal(cardinality) * 5
        A = rng.standard_normal((measurements, 100))
        x = cp.Variable(100)
        l1.append(cp.Problem(cp.Minimize(cp.norm1(x)), [A @ x == A @ x0]).solve())
        recovered.append(bool(np.linalg.norm(x.value - x0) <= 1e-2 * np.linalg.norm(x0)))
        half.append(np.sqrt(abs(x0)).sum())
        trials.append((A, x0))
    print("recovery", l1, recovered, half)
    data("nlp_sparse_recovery", **{f"A{k}": A for k, (A, _) in enumerate(trials)}, x0=[x0 for _, x0 in trials])
    record(
        f"{FOLDER}/sparse_recovery",
        f"{FOLDER}/sparse_recovery.ipynb",
        "derived",
        {"l1_objective": l1, "l1_recovered": recovered, "half_objective": half[0]},
        rtol=1e-5,
        atol=1e-4,
        note="Three single trials instead of 100 trials on a grid. L1 values from CVXPY; half_objective is the sum of "
        "square roots at the signal, which the nonconvex problem recovers in the first trial.",
    )

    rng = np.random.default_rng(42)
    m_, n_ = 200, 8
    label = rng.choice([-1, 1], m_)
    X = np.hstack([np.ones((m_, 1)), rng.standard_normal((m_, n_)) + 0.45 * label[:, None] * rng.uniform(0, 1.5, n_)])
    theta = cp.Variable(n_ + 1)

    def fit(y, weights=None):
        weights = np.ones(m_) if weights is None else weights
        value = cp.Problem(cp.Minimize(weights @ cp.logistic(-cp.multiply(y, X @ theta)))).solve()
        return value, np.logaddexp(0, -y * (X @ theta.value))

    clean, _ = fit(label)
    worst = np.argsort(1 / (1 + np.exp(-(X @ theta.value))))[-6:][::-1]
    flipped = label.copy()
    flipped[worst] *= -1
    attacked, loss = fit(flipped)
    values = []
    for start in range(40):  # alternate between the weights and the coefficients
        loss = loss if start == 0 else rng.uniform(0, 1, m_)
        previous = np.inf
        while True:
            weights = np.zeros(m_)
            weights[np.argsort(loss)[: round(0.95 * m_)]] = 1
            trimmed, loss = fit(flipped, weights)
            if previous - trimmed < 1e-9:
                break
            previous = trimmed
        values.append(trimmed)
    print("trimmed", values[0], np.sort(values)[:5])
    data("nlp_trimmed_log_reg", X=X, y=label)
    record(
        f"{FOLDER}/trimmed_log_reg",
        f"{FOLDER}/trimmed_log_reg.py",
        "derived",
        {"clean": clean, "attacked": attacked, "trimmed": min(values)},
        rtol=1e-5,
        note="CVXPY on synthetic data with 200 samples, 8 features and 3 percent flipped labels instead of MNIST. The "
        "trimmed value is the best of 40 starts of an alternating method.",
    )


if __name__ == "__main__":
    save("nlp", [convex_looking, geometry, learning])
