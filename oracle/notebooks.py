"""Reference values for the root notebooks, notebooks/, derivatives/, dgp/ and dqcp/.

python oracle/notebooks.py <checkout of cvxpy/examples> [function ...]
"""

import re
import tempfile
from pathlib import Path

import cvxpy as cp
import numpy as np
from _common import cells, data, qcp_solver, record, run, save

BOOKS = "notebooks"


def networks():
    ns, v = run("routing.ipynb", stop_after=1)
    record(
        "routing",
        "routing.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="The saved notebook output is 8.30566. The second cell draws data for a grid but has no model.",
    )

    # a small instance in the text format that the notebook reads
    rng = np.random.default_rng(4)
    nodes, commodities = 12, 3
    arcs = [(i, (i + s) % nodes) for i in range(nodes) for s in (1, 3, 5)]
    supply = np.zeros((nodes, commodities), int)
    for k in range(commodities):
        source, sink = rng.choice(nodes, 2, replace=False)
        supply[source, k], supply[sink, k] = 10, -10
    cost = rng.integers(1, 20, (len(arcs), commodities))
    single = np.where(rng.random((len(arcs), commodities)) < 0.3, rng.integers(4, 9, (len(arcs), commodities)), -1)
    pointer = np.where(np.arange(len(arcs)) % 2 == 0, np.arange(len(arcs)) // 2 + 1, 0)
    mutual = rng.integers(6, 12, len(arcs) // 2)
    with tempfile.TemporaryDirectory() as folder:
        name = Path(folder) / "small"

        def write(suffix, rows):
            name.with_suffix(suffix).write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))

        write(".nod", [[commodities], [nodes], [len(arcs)], [len(mutual)]])
        write(".mut", [[i + 1, c] for i, c in enumerate(mutual)])
        write(
            ".arc",
            [
                [a + 1, i + 1, j + 1, k + 1, cost[a, k], single[a, k], pointer[a]]
                for a, (i, j) in enumerate(arcs)
                for k in range(commodities)
            ],
        )
        write(".sup", [[i + 1, k + 1, supply[i, k]] for i in range(nodes) for k in range(commodities)])
        ns, v = run("MMCF.ipynb", replace=[("'instance/64-4-1'", repr(str(name))), ("mcpFileData.close()", "")])
    data("mmcf", arcs=arcs, supply=supply, cost=cost, single=single, pointer=pointer, mutual=mutual)
    record(
        "mmcf",
        "MMCF.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="Generated instance with 12 nodes, 36 arcs and three commodities; the instance files are not in the "
        "upstream repository.",
    )


def lessons():
    def python3(name):
        """The code cells with the Python 2 print statements rewritten."""
        source = "\n".join(cells(f"{BOOKS}/{name}.ipynb"))
        source = re.sub(r"^(\s*print .*?)\s+#.*$", r"\1", source, flags=re.M)
        source = re.sub(r"^(\s*)print\s+([^(\s=].*)$", r"\1print(\2)", source, flags=re.M)
        return re.sub(r"^%.*$", "", source, flags=re.M)

    values = []
    original = cp.Problem.solve

    def logged(self, *args, **kwargs):
        values.append(original(self))
        return values[-1]

    cp.Problem.solve = logged
    ns = {}
    text = python3("tutorial")
    text = text.replace("Variable(4, 7)", "Variable((4, 7))").replace("Parameter(4, 7,", "Parameter((4, 7),")
    text = text.replace(
        "prob.constraints[0] = (x + y <= 3)", "prob = cvx.Problem(prob.objective, [x + y <= 3, x - y >= 1])"
    )
    text = text.replace("prob.objective = Maximize(x + y)", "prob = cvx.Problem(cvx.Maximize(x + y), prob.constraints)")
    text = text.replace("xi[i,0]", "xi[i]")
    exec(text[: text.index("from multiprocessing import Pool")], ns)
    print(len(values), values[:8])
    np.random.seed(1)
    data("tutorial", A_box=np.random.randn(10, 5), b_box=np.random.randn(10), A=ns["A"], b=ns["b"])
    record(
        f"{BOOKS}/tutorial",
        f"{BOOKS}/tutorial.ipynb",
        "executed",
        {
            "first": values[0],
            "maximum": values[2],
            "relaxed": values[3],
            "infeasible": bool(values[4] == np.inf),
            "unbounded": bool(values[5] == -np.inf),
            "box_least_squares": values[6],
            "tradeoff": values[7:57:7],
        },
        rtol=1e-5,
        note="Every seventh of the 50 weights of the trade-off curve.",
    )
    values.clear()
    text = python3("advanced")
    exec(text[: text.index("prob.solve(solver=CVXOPT)")], ns)
    duals = ns["prob"], values[:2]
    x, y = cp.Variable(), cp.Variable()
    cons = [x + y == 1, x - y >= 1]
    original(cp.Problem(cp.Minimize(cp.square(x - y)), cons))
    print(duals[1], cons[1].dual_value)
    record(
        f"{BOOKS}/advanced",
        f"{BOOKS}/advanced.ipynb",
        "executed",
        {"objective": values[0], "dual": float(cons[1].dual_value), "norms": values[1]},
        rtol=1e-5,
        atol=1e-5,
    )
    cp.Problem.solve = original

    ns, v = run(
        f"{BOOKS}/pa3p18.ipynb",
        replace=[
            ("np.matrix(", "np.asarray("),
            ("A * np.ones((n, 1))", "A @ np.ones(n)"),
            ("np.random.rand(n, 1)", "np.random.rand(n)"),
            ("c.T * x", "c @ x"),
            ("A * x", "A @ x"),
        ],
    )
    data("pa3p18", A=ns["A"], b=ns["b"], c=ns["c"])
    record(
        f"{BOOKS}/pa3p18", f"{BOOKS}/pa3p18.ipynb", "executed", {"lower_bound": v[0], "upper_bound": ns["U"]}, rtol=1e-5
    )

    ns, v = run(
        f"{BOOKS}/pa13p3.ipynb",
        upto=8,
        replace=[
            (
                "r_min = pbar.T * x_unif",
                "pbar, x_unif, S, one = map(lambda a: np.asarray(a).squeeze(), (pbar, x_unif, S, one))"
                "\nr_min = pbar @ x_unif",
            ),
            ("max(-x, 0)", "neg(x)"),
            ("one.T * ", "one @ "),
            ("pbar.T * x", "pbar @ x"),
        ],
    )
    data("pa13p3", pbar=ns["pbar"], S=ns["S"])
    record(
        f"{BOOKS}/pa13p3",
        f"{BOOKS}/pa13p3.ipynb",
        "executed",
        {
            "risk_unconstrained": v[0],
            "risk_long_only": v[1],
            "risk_short_limit": v[2],
            "long_only": v[3::2],
            "short_limit": v[4::2],
        },
        rtol=1e-5,
        atol=1e-8,
    )

    ns, v = run(f"{BOOKS}/soc.ipynb", stop_after=3)
    data("soc", p=ns["p"])
    record(
        f"{BOOKS}/soc",
        f"{BOOKS}/soc.ipynb",
        "executed",
        {"objective": v[0], "midpoint": ns["p0"]},
        rtol=1e-5,
        atol=1e-5,
    )


def programs():
    folder = f"{BOOKS}/dqcp"
    qcp_solver[0] = cp.ECOS  # Clarabel does not decide the feasibility problems close to the optimum
    ns, v = run(f"{folder}/concave_fractional_function.ipynb")
    record(
        f"{folder}/concave_fractional_function",
        f"{folder}/concave_fractional_function.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
    )
    ns, v = run(f"{folder}/hypersonic_shape_design.ipynb", stop_after=1, replace=[("qcp=True", "qcp=True, eps=1e-7")])
    record(
        f"{folder}/hypersonic_shape_design",
        f"{folder}/hypersonic_shape_design.ipynb",
        "executed",
        {"objective": v[0], "width": float(ns["x"].value)},
        rtol=1e-5,
    )
    ns, v = run(f"{folder}/minimum_length_least_squares.ipynb")
    data("minimum_length_least_squares", A=ns["A"], b=ns["b"])
    record(
        f"{folder}/minimum_length_least_squares",
        f"{folder}/minimum_length_least_squares.ipynb",
        "executed",
        {"objective": int(v[0])},
    )

    folder = f"{BOOKS}/dgp"
    ns, v = run(f"{folder}/dgp_fundamentals.ipynb", stop_after=1)
    record(
        f"{folder}/dgp_fundamentals",
        f"{folder}/dgp_fundamentals.ipynb",
        "executed",
        {"objective": v[0], "x": float(ns["x"].value), "y": float(ns["y"].value), "z": float(ns["z"].value)},
        rtol=1e-5,
    )
    ns, v = run(f"{folder}/max_volume_box.ipynb")
    record(
        f"{folder}/max_volume_box",
        f"{folder}/max_volume_box.ipynb",
        "executed",
        {
            "objective": v[0],
            "h": float(ns["h"].value),
            "wall_sensitivity": float(ns["constraints"][0].dual_value),
            "floor_sensitivity": float(ns["constraints"][1].dual_value),
        },
        rtol=1e-5,
    )
    ns, v = run(f"{folder}/pf_matrix_completion.ipynb")
    record(
        f"{folder}/pf_matrix_completion",
        f"{folder}/pf_matrix_completion.ipynb",
        "executed",
        {"objective": v[0], "X": ns["X"].value},
        rtol=1e-5,
        atol=1e-4,
    )
    ns, v = run(f"{folder}/power_control.ipynb")
    q, gain = cp.Variable(5), ns["G"]
    interference = (gain - np.diag(np.diag(gain))) @ q
    limits = [q >= 0.1, q <= 5, 0.2 * (0.5 + interference) <= cp.multiply(np.diag(gain), q)]
    separate = cp.Problem(cp.Minimize(cp.sum(q)), limits).solve()
    record(
        f"{folder}/power_control",
        f"{folder}/power_control.ipynb",
        "executed",
        {"objective": v[0], "p": ns["p"].value, "objective_separate_powers": separate},
        rtol=1e-5,
        note="Upstream multiplies every interference gain by the sum of all powers, because the comprehension uses p "
        "instead of p[k]. The first two values follow that code; objective_separate_powers is derived with p[k].",
    )
    ns, v = run(f"{folder}/rank_one_nmf.ipynb")
    record(
        f"{folder}/rank_one_nmf",
        f"{folder}/rank_one_nmf.ipynb",
        "executed",
        {"objective": v[0], "outer_product": ns["outer_product"].value},
        rtol=1e-5,
    )


def derivatives():
    folder = f"{BOOKS}/derivatives"
    log = "answers.append([x.value.item(), y.value.item(), z.value.item()])"
    ns, v = run(
        f"{folder}/fundamentals.ipynb",
        replace=[
            (
                "problem = cp.Problem(objective, constraints)",
                "problem = cp.Problem(objective, constraints); answers = []",
            ),
            ("x_hat = ", "forward = [x.delta.item(), y.delta.item(), z.delta.item()]\nx_hat = "),
            ("problem.solve(gp=True)\n", f"problem.solve(gp=True); {log}\n"),
            ("float((original - eta*dalpha.T @ dalpha).value)", "(original - eta*dalpha.T @ dalpha).value.item()"),
            ("print(x.value)", log),
            ("actual = f(x, y, z).value", "actual = float(f(x, y, z).value)"),
        ],
    )
    print(ns["answers"], ns["forward"], ns["original"], ns["predicted"], ns["actual"])
    record(
        f"{folder}/fundamentals",
        f"{folder}/fundamentals.ipynb",
        "executed",
        {
            "solution": ns["answers"][0],
            "change": ns["forward"],
            "perturbed": ns["answers"][1],
            "original": ns["original"],
            "predicted": ns["predicted"],
            "actual": ns["actual"],
        },
        rtol=1e-4,
        atol=1e-6,
        note="Derivatives of the solution from diffcp. The port takes central differences of solutions.",
    )
    ns, v = run(f"{folder}/queuing_design.ipynb", upto=1)
    mu, lam = ns["mu"], ns["lam"]
    first = {"objective": v[0], "mu": mu.value, "lam": lam.value}
    for parameter in ns["problem"].parameters():
        parameter.value = 1.01 * parameter.value
    ns["problem"].solve(gp=True)
    record(
        f"{folder}/queuing_design",
        f"{folder}/queuing_design.ipynb",
        "executed",
        {**first, "mu_after": mu.value, "lam_after": lam.value},
        rtol=1e-5,
        atol=2e-5,
        note="Solution before and after an increase of all parameters by one percent.",
    )

    rng = np.random.default_rng(243)
    n, m, count = 20, 10, 40
    A, c = rng.standard_normal((m, n)) / 10, abs(rng.standard_normal(m))
    inputs = np.exp(rng.standard_normal((count, n))) + np.exp(rng.standard_normal((count, n)))
    y, total = cp.Variable((m, count)), 0  # logarithms of the outputs
    prediction = np.log(c)[:, None] + A @ np.log(inputs).T
    total = cp.sum(cp.exp(prediction - y) + cp.exp(y - prediction))
    value = cp.Problem(cp.Minimize(total), [y[:-1] <= y[1:]]).solve()
    theta, log_c = cp.Variable((n, m)), cp.Variable((m, 1))
    error = theta.T @ np.log(inputs).T + log_c @ np.ones((1, count)) - y.value
    data("structured_prediction", A=A, c=c, inputs=inputs)
    record(
        f"{folder}/structured_prediction",
        f"{folder}/structured_prediction.ipynb",
        "derived",
        {"objective": value, "least_squares": cp.Problem(cp.Minimize(cp.sum_squares(error) / count)).solve()},
        rtol=1e-5,
        note="CVXPY on 40 inputs drawn with NumPy; upstream draws 100 with PyTorch.",
    )


if __name__ == "__main__":
    save("notebooks", [networks, lessons, programs, derivatives])
