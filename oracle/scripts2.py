"""Reference values for the ADMM, branch and bound, SDP, design, expr_trees/ and extensions/ scripts.

python oracle/scripts2.py <checkout of cvxpy/examples> [function ...]
"""

import itertools
import random

import cvxpy as cp
import numpy as np
from _common import cells, data, record, run, save

TO_NUMPY = [
    ("import cvxopt", "import cvxopt, numpy as np\nwrap = lambda a: np.array(a, float).squeeze()"),
    *[
        (f"cvxopt.{f}({a})", f"wrap(cvxopt.{f}({a}))")
        for f in ("normal", "uniform")
        for a in ("m,n", "n,1", "n,n", "n, n", "n, 1", "1, 1", "n,p", "n", "num_assets", "num_assets, num_factors")
    ],
]


def admm():
    ns, _ = run(
        "admm_example.py",
        replace=[
            ("Variable(3,1)", "Variable(3)"),
            ("transpose()[0]", "transpose()"),
            ("np.array(znew.value)", "np.array(znew.value).reshape(3, 1)"),
            ("pool.close()", "globals().update(z=z, a=a)"),
            ("pool.join()", "pass"),
        ],
    )
    data("admm_example", a=ns["a"])
    record(
        "admm_example",
        "admm_example.py",
        "executed",
        {"z": ns["z"].ravel()},
        rtol=2e-5,
        atol=1e-5,
        note="The iterate inherits the tolerance of 550 inner conic solves; it is 2e-6 away from the closed form.",
    )

    ns, v = run("consensus_admm.py", replace=[("randn(m, 1)", "randn(m)"), ("zeros((n, 1))", "zeros(n)")])
    x = ns["xbar"]
    data("consensus_admm", A=ns["A"], b=ns["b"])
    record(
        "consensus_admm",
        "consensus_admm.py",
        "executed",
        {
            "objective": ns["result"],
            "admm_objective": np.sum((ns["A"] @ x - ns["b"]) ** 2) + ns["gamma"] * np.abs(x).sum(),
        },
        rtol=1e-5,
        note="admm_lasso.py is the same script.",
    )

    ns, _ = run(
        "admm_svm_pool.py",
        replace=[
            ("range(N/2)", "range(N//2)"),
            ("fi = map(svm, data_splits)", "fi = list(map(svm, data_splits))"),
            ("(n+1, 1)", "n+1"),
            ("a.T*w[:-1]", "a[:, 0]@w[:-1]"),
            ("[0] > 0", " > 0"),
        ],
    )
    data("admm_svm_pool", label=[b for b, _ in ns["data"]], sample=[a.ravel() for _, a in ns["data"]])
    record(
        "admm_svm_pool",
        "admm_svm_pool.py",
        "executed",
        {"w": ns["w_avg"], "misclassified": int(ns["get_error"](ns["w_avg"]).split()[0])},
        rtol=1e-4,
        atol=1e-5,
        note="Consensus iterate after ten rounds, sensitive to the inner tolerance.",
    )

    ns, _ = run(
        "admm_svm_procs.py",
        until="# Get f + rho" if "# Get f + rho" in cells("admm_svm_procs.py")[0] else "def run_process",
        replace=[("range(N/2)", "range(N//2)"), ("a.T*x[:-1]", "a[:, 0]@x[:-1]"), ("[0] > 0", " > 0")],
    )
    # the worker processes are replaced by a loop with the same updates
    x, n, parts = ns["x"], ns["n"], ns["f"]
    xbar, u = cp.Parameter(n, value=np.zeros(n)), [np.zeros(n) for _ in parts]
    shift = cp.Parameter(n)
    problems = [cp.Problem(cp.Minimize(f + ns["rho"] / 2 * cp.sum_squares(x - shift))) for f in parts]
    for _ in range(ns["MAX_ITER"]):
        points = []
        for k, problem in enumerate(problems):
            shift.value = xbar.value - u[k]
            problem.solve()
            points.append(x.value)
        xbar.value = sum(points) / len(points)
        u = [uk + p - xbar.value for uk, p in zip(u, points)]
    data("admm_svm_procs", label=[b for b, _ in ns["data"]], sample=[a.ravel() for _, a in ns["data"]])
    record(
        "admm_svm_procs",
        "admm_svm_procs.py",
        "executed",
        {"w": xbar.value, "misclassified": int(ns["get_error"](xbar.value).split()[0])},
        rtol=1e-4,
        atol=1e-5,
        note="Consensus iterate after 20 rounds; the worker processes are replaced by a serial loop.",
    )

    rng = np.random.RandomState(0)
    m, n, rho = 30, 60, 1.0
    A, b = rng.randn(4, m, n), rng.randn(4, m)
    x, shift = cp.Variable(n), cp.Parameter(n)
    parts = [cp.norm(A[k] @ x + b[k], 2) for k in range(4)] + [cp.norm(x, 1)]
    problems = [cp.Problem(cp.Minimize(f + rho / 2 * cp.sum_squares(x - shift))) for f in parts]
    xbar, u = np.zeros(n), np.zeros((5, n))
    for _ in range(10):
        points = []
        for k, problem in enumerate(problems):
            shift.value = xbar - u[k]
            problem.solve()
            points.append(x.value)
        xbar = sum(points) / 5
        u = u + np.array(points) - xbar
    value = sum(np.linalg.norm(A[k] @ xbar + b[k]) for k in range(4)) + np.abs(xbar).sum()
    data("mpi_consensus_admm", A=A, b=b)
    record(
        "mpi_consensus_admm",
        "mpi_consensus_admm.py",
        "derived",
        {"admm_objective": value},
        rtol=1e-4,
        note="Upstream redraws the matrices in every iteration, so its iterates are not reproducible. The data is "
        "drawn once here (m=30, n=60 instead of 500 and 1000) and the same iteration is run with CVXPY. The "
        "iterate inherits the tolerance of 50 inner solves.",
    )


def advanced():
    ns, v = run("advanced/acent.py", stop_after=1, replace=[*TO_NUMPY, ("A*tmp", "A@tmp")])
    data("acent", A=ns["A"], b=ns["b"])
    record("advanced/acent", "advanced/acent.py", "executed", {"objective": v[0], "x": ns["x"].value}, rtol=1e-5)
    ns, v = run("advanced/circuits.py")
    record(
        "advanced/circuits",
        "advanced/circuits.py",
        "executed",
        {"voltages": [n.voltage.value for n in ns["nodes"]]},
        atol=1e-5,
    )
    ns, v = run(
        "advanced/image_processing.py",
        stop_after=1,
        replace=[
            *TO_NUMPY,
            (".size", ".shape"),
            ("cvxopt.matrix(0.0,(n,n))", "np.zeros((n, n))"),
            ("Variable(n,n)", "Variable((n, n))"),
        ],
    )
    data(
        "image_processing",
        gradx=np.reshape(ns["denoise_gradx"], (32, 32)),
        grady=np.reshape(ns["denoise_grady"], (32, 32)),
    )
    record("advanced/image_processing", "advanced/image_processing.py", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(
        "advanced/optimal_control.py",
        stop_after=1,
        replace=[
            *TO_NUMPY,
            ("A*x_prev + B*self.u", "A@x_prev + B@self.u"),
            (
                "map(constraints.append, (s.constraint for s in stages))",
                "constraints += [s.constraint for s in stages]",
            ),
        ],
    )
    data("optimal_control", **{k: ns[k] for k in ("A", "B", "x_init", "x_final")})
    record("advanced/optimal_control", "advanced/optimal_control.py", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(
        "advanced/stock_tradeoff.py",
        stop_after=100,
        replace=[
            *TO_NUMPY,
            ("cvxopt.exp(", "np.exp("),
            ("cvxopt.spdiag(", "np.diag("),
            ("w.T*(F*F.T + D*D)*w", "w@(F@F.T + D@D)@w"),
            ("mu.T*w,", "mu@w,"),
            ("(expected_return[0], math.sqrt(risk[0]))", "(expected_return, math.sqrt(risk))"),
        ],
    )
    data("stock_tradeoff", mu=ns["mu"], F=ns["F"], d=np.diag(ns["D"]))
    record(
        "advanced/stock_tradeoff",
        "advanced/stock_tradeoff.py",
        "executed",
        {"objectives": v[::11]},
        rtol=1e-5,
        note="Every eleventh of the 100 upstream risk aversion values.",
    )

    size = 16
    r, c = np.mgrid[:size, :size]
    image = ((r - 5) ** 2 + (c - 5) ** 2 <= 14) | ((abs(r - 11) <= 2) & (c >= 7) & (c <= 13)) | (r + c == 24)
    x = cp.Variable((size, size), boolean=True)
    cons = [cp.sum(x, axis=0) == image.sum(axis=0), cp.sum(x, axis=1) == image.sum(axis=1)]
    for lines in (r + c, r - c):
        cons += [cp.sum(x[lines == k]) == image[lines == k].sum() for k in np.unique(lines)]
    overlap = cp.Problem(cp.Minimize(cp.sum(x[image])), cons).solve()
    data("discrete_tomography", image=image.astype(int))
    record(
        "advanced/discrete_tomography",
        "advanced/cheshire_tomography.py",
        "derived",
        {"objective": round(overlap)},
        note="Same constraints as upstream on a simple geometric 16x16 pattern instead of the upstream picture; "
        "solved with CVXPY and HiGHS.",
    )


def bounds():
    ns, _ = run(
        "branch_and_bound.py",
        replace=[("numpy.matrix(", "numpy.asarray("), ("randn(m, 1)", "randn(m)"), ("A*x - b", "A@x - b")],
    )
    data("branch_and_bound", A=ns["A"], b=ns["b"])
    signs = np.array(list(itertools.product([-1, 1], repeat=10)))
    left, right = signs @ ns["A"][:, :10].T, signs @ ns["A"][:, 10:].T - ns["b"]
    best = min((((left + row) ** 2).sum(axis=1).min()) for row in right)
    assert np.isclose(best, ns["best_solution"], rtol=1e-6)
    record(
        "branch_and_bound",
        "branch_and_bound.py",
        "executed",
        {"objective": ns["best_solution"], "x": ns["best_x"]},
        note=f"Upstream visits {ns['visited']} nodes; the optimum was confirmed by enumerating all 2^20 points.",
    )

    largest = 12
    ns, _ = run(
        "relax_and_round.py",
        replace=[
            ("numpy.matrix(", "numpy.asarray("),
            ("A*x + B*z", "A@x + B@z"),
            ("randn(n, 1)", "randn(n)"),
            ("size=(n, 1)", "size=n"),
            ("size=(m, 1)", "size=m"),
            ("n = 20\nvals", "n = 2\nvals"),
            ("range(1, 36)", f"range(1, {largest + 1})"),
            ("    #x.boolean = False", "    kept.append((A, B, c))"),
            ("def example(", "kept = []\n\n\ndef example("),
            ("numpy.around(x, 3)", "float(x)"),
        ],
    )
    kept = ns["kept"][-largest:]
    assert len(kept) == largest
    data("relax_and_round", **{f"{k}{n + 1}": d for n, part in enumerate(kept) for k, d in zip("ABc", part)})
    record(
        "relax_and_round",
        "relax_and_round.py",
        "executed",
        {k: ns[k][-largest:] for k in ("relaxed", "rounded", "truth")},
        rtol=1e-5,
        atol=1e-5,
        note="Sizes 1 to 12 instead of 1 to 35; the 20-dimensional example before the loop is skipped.",
    )


def shapes():
    ns, v = run(
        "fig6_9.py",
        stop_after=10,
        replace=[
            ("cvxopt.matrix(corrupt)", "corrupt"),
            ("cvxopt.matrix(D)", "np.asarray(D)"),
            ("sparse.diags_array(ee, offsets=range(-1,1), shape=(n, n))", "sparse.spdiags(ee, range(-1, 1), n, n)"),
        ],
    )
    data("fig6_9", corrupt=ns["corrupt"], D=ns["D"][:3, :3])
    record("fig6_9", "fig6_9.py", "executed", {"objectives": v}, rtol=1e-4, atol=1e-4)
    ns, v = run(
        "floor_packing.py",
        stop_after=1,
        replace=[("geo_mean(vstack(", "geo_mean(hstack("), ("import Minimize", "import hstack, Minimize")],
    )
    record("floor_packing", "floor_packing.py", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(
        "fmmc.py",
        replace=[
            ("cvxpy.Variable(n,n)", "cvxpy.Variable((n,n))"),
            (
                "def print_result(P, n, eps: float = 1e-8):",
                "def print_result(*a):\n  return\ndef unused(P, n, eps=1e-8):",
            ),
        ],
    )
    record("fmmc", "fmmc.py", "executed", {"objectives": v}, rtol=1e-5)
    for seed in range(100):  # the random instance is often infeasible
        ns, v = run(
            "qcqp.py",
            stop_after=1,
            replace=[
                *TO_NUMPY,
                ("cvxopt.spmatrix(1.0, range(n), range(n))", "np.eye(n)"),
                ("P0.T * P0", "P0.T @ P0"),
                ("P1.T*P1", "P1.T@P1"),
                ("P2.T*P2", "P2.T@P2"),
                ("P3.T*P3", "P3.T@P3"),
            ],
            seed=seed,
        )
        if np.isfinite(v[0]):
            break
    data(
        "qcqp", P=[ns[f"P{k}"] for k in range(4)], q=[ns[f"q{k}"] for k in range(4)], r=[ns[f"r{k}"] for k in range(4)]
    )
    record(
        "qcqp",
        "qcqp.py",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note=f"Unseeded upstream; seed {seed} is the first one that gives a feasible instance.",
    )
    ns, v = run("sdp.py", stop_after=1, replace=[("np.matrix(", "np.array(np.matrix("), ("0.8 1')", "0.8 1'))")])
    record("sdp", "sdp.py", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run("engineering_design/truss_topology_design.py")
    data("truss", lengths=ns["lengths"], directions=ns["directions"], f=ns["f"])
    record(
        "engineering_design/truss_topology_design",
        "engineering_design/truss_topology_design.py",
        "executed",
        {"weights": v},
        rtol=1e-5,
    )


def expr_trees():
    folder = "expr_trees"
    ns, v = run(f"{folder}/helloworld.py", replace=[("n = 1000", "n = 200"), ("m = 100", "m = 20")], stop_after=1)
    data("helloworld", kernel=ns["kernel"], noisy=ns["noisy_signal"])
    record(
        f"{folder}/helloworld",
        f"{folder}/helloworld.py",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="n=200 and m=20 instead of 1000 and 100.",
    )
    ns, v = run(
        f"{folder}/1D_convolution.py",
        replace=[
            ("n = 1000", "n = 100"),
            ("m = 1001", "m = 101"),
            ("DENSITY = 0.008", "DENSITY = 0.05"),
            ("conv(kernel, signal) #+ noise", "conv(kernel, signal) + noise"),
        ],
        stop_after=1,
    )
    data("convolution_1d", kernel=ns["kernel"], noisy=ns["noisy_signal"].value)
    record(
        f"{folder}/convolution_1d",
        f"{folder}/1D_convolution.py",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="n=100 and m=101 instead of 1000 and 1001. The noise term, commented out upstream, is switched on; "
        "without it the optimum is zero.",
    )
    ns, v = run(
        f"{folder}/portfolio.py",
        replace=[("n = 8000", "n = 200"), ("np.matrix(S)", "S"), ("time.clock", "time.time")],
        stop_after=1,
    )
    data("expr_portfolio", pbar=ns["pbar"], S=ns["S"])
    record(
        f"{folder}/portfolio",
        f"{folder}/portfolio.py",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="n=200 instead of 8000.",
    )
    ns, v = run(
        f"{folder}/portfolio_profiler.py",
        stop_after=1,
        replace=[
            ("n = 10000", "n = 500"),
            ("m = 100", "m = 20"),
            ("density=0.01", "density=0.1"),
            ("time.clock", "time.time"),
        ],
    )
    data("portfolio_profiler", pbar=ns["pbar"], F=ns["F"].toarray(), d=ns["D"].data, Z=ns["Z"])
    record(
        f"{folder}/portfolio_profiler",
        f"{folder}/portfolio_profiler.py",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="n=500 and m=20 with density 0.1 instead of 10000, 100 and 0.01.",
    )

    size = 32
    r, c = np.mgrid[:size, :size]
    image = 0.2 + 0.6 * ((r - 12) ** 2 + (c - 18) ** 2 <= 60) * (c / size) + 0.3 * (r > 22)
    unknown = np.zeros((size, size), bool)
    for slope, start in ((1, 0), (-1, 28), (2, -12)):
        unknown |= abs(r - slope * c - start) <= 1
    x = cp.Variable((size, size))
    down = cp.vstack([x[1:] - x[:-1], np.zeros((1, size))])
    right = cp.hstack([x[:, 1:] - x[:, :-1], np.zeros((size, 1))])
    touched = unknown.copy()
    touched[:-1] |= unknown[1:]
    touched[:, :-1] |= unknown[:, 1:]
    length = cp.norm(cp.vstack([down[touched], right[touched]]), 2, axis=0)
    value = cp.Problem(cp.Minimize(cp.sum(length)), [x[~unknown] == image[~unknown]]).solve()
    data("inpainting", image=image, unknown=unknown.astype(int))
    record(
        f"{folder}/inpainting",
        f"{folder}/inpainting.py",
        "derived",
        {"objective": value},
        rtol=1e-5,
        note="Same model on a synthetic 32x32 image; the photo upstream loads from SciPy is no longer shipped.",
    )


def extensions():
    source = cells("extensions/feature_selection.py")[0]
    ns = {}
    exec("import numpy as np\n" + source[source.index("np.random.seed") : source.index("# Construct problem")], ns)
    label = np.array([b for b, _ in ns["data"]])
    sample = np.array([a.ravel() for _, a in ns["data"]])
    best = np.inf
    for keep in itertools.combinations(range(10), 6):
        a, b = cp.Variable(6), cp.Variable()
        slack = cp.pos(1 - cp.multiply(label, sample[:, keep] @ a - b))
        best = min(best, cp.Problem(cp.Minimize(cp.norm(a, 2) + 0.1 * cp.sum(slack))).solve())
    data("feature_selection", label=label, sample=sample)
    record(
        "extensions/feature_selection",
        "extensions/feature_selection.py",
        "derived",
        {"objective": best},
        rtol=1e-5,
        note="Best of the 210 supports with six features, each solved with CVXPY. Upstream uses an ADMM "
        "heuristic without a guarantee.",
    )
    A, z = np.arange(1, 10).reshape(3, 3).T, np.array([3, 7, 9])
    value, x = min((int(((A @ np.array(x) - z) ** 2).sum()), x) for x in itertools.product([0, 1], repeat=3))
    record(
        "extensions/integer_ls",
        "extensions/integer_ls.py",
        "derived",
        {"objective": value, "x": x},
        note="Enumeration of the eight points.",
    )
    source = cells("extensions/sudoku.py")[0]
    ns = {"cvxopt": type("m", (), {"matrix": staticmethod(lambda v: np.array(v).T)})}
    exec(source[source.index("solution = ") : source.index("def row")], ns)
    grid, known = ns["solution"], ns["known"]
    record(
        "extensions/sudoku",
        "extensions/sudoku.py",
        "derived",
        {"grid": grid},
        note="Completed grid printed in the upstream script, of which 27 entries are given.",
    )
    data("sudoku", clues=[(r, c, grid[r, c]) for r, c in known])
    random.seed(1)
    source = cells("extensions/three_sat.py")[0]
    ns = {"random": random}
    exec(
        "VARIABLES = 250\nCLAUSES_PER_VARIABLE = 3\n" + source[source.index("solution = ") : source.index("\nvars = ")],
        ns,
    )
    data("three_sat", variables=[v for v, _ in ns["clauses"]], negated=[g for _, g in ns["clauses"]])
    record(
        "extensions/three_sat",
        "extensions/three_sat.py",
        "derived",
        {"satisfied": len(ns["clauses"])},
        note="The instance is generated around a satisfying assignment, so all clauses can be satisfied.",
    )
    np.random.seed(1)
    xy = np.hstack([np.random.uniform(-100, 100, size=(10, 1)), np.random.uniform(-100, 100, size=(10, 1))])
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    cost = {(1 << i, i): 0.0 for i in range(10)}
    for mask in range(1, 1 << 10):  # Held-Karp for the shortest open path
        for last in range(10):
            if (mask, last) in cost:
                for nxt in range(10):
                    if not mask >> nxt & 1:
                        key = (mask | 1 << nxt, nxt)
                        cost[key] = min(cost.get(key, np.inf), cost[mask, last] + dist[last, nxt])
    data("extensions_tsp", xy=xy)
    record(
        "extensions/tsp",
        "extensions/tsp.py",
        "derived",
        {"objective": min(cost[1023, i] for i in range(10))},
        note="Dynamic program over subsets. Upstream compares an ADMM heuristic with a time-limited solver run.",
    )


if __name__ == "__main__":
    save("scripts2", [admm, advanced, bounds, shapes, expr_trees, extensions])
