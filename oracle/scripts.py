"""Reference values for the scripts in the root folder, flows/ and machine_learning/.

python oracle/scripts.py <checkout of cvxpy/examples> [function ...]
"""

import numpy as np
from _common import data, record, run, save


def flows():
    import pickle

    from _common import UPSTREAM

    graph = pickle.loads((UPSTREAM / "flows" / "graph_data").read_bytes())  # plain dict of tuples, protocol 0
    data("flow_graph", edges=np.array(graph["edges"], float))
    ns, v = run("flows/max_flow.py")
    record("flows/max_flow", "flows/max_flow.py", "executed", {"objective": v[0]})
    ns, v = run("flows/leaky_edges.py")
    record("flows/leaky_edges", "flows/leaky_edges.py", "executed", {"objective": v[0]})
    ns, v = run(
        "flows/incidence_matrix.py",
        replace=[("cp.vstack([f for f in flows] + [source, sink])", "cp.hstack([flows, source, sink])")],
    )
    record("flows/incidence_matrix", "flows/incidence_matrix.py", "executed", {"objective": v[0]})
    patches = [
        ("cp.Parameter((COMMODITIES, 1))", "np.zeros(COMMODITIES)"),
        ("commodity_vec.value = np.zeros((COMMODITIES, 1))", "pass"),
        ("commodity_vec.value[i]", "commodity_vec[i]"),
        ("self.capacity.flatten()", "self.capacity"),
        ("np.array(capacity)", "capacity"),
    ]
    _, upstream = run("flows/commodity_flow.py", replace=patches)
    _, conserving = run(
        "flows/commodity_flow.py", replace=[*patches, ("append(-self.in_flow)", "append(self.in_flow)")]
    )
    record(
        "flows/commodity_flow",
        "flows/commodity_flow.py",
        "executed",
        {"objective": upstream[0], "objective_conserving": conserving[0]},
        note="Upstream both ends of an edge receive the same signed flow, so flow is created on the edges "
        "(objective). objective_conserving is the upstream script with that sign corrected.",
    )


def machine_learning():
    pick = slice(None, None, 7)
    folder = "machine_learning"
    for name in ("lasso_regression", "ridge_regression"):
        ns, v = run(f"{folder}/{name}.ipynb")
        data(f"ml_{name}", X=ns["X_train"], Y=ns["Y_train"], X_test=ns["X_test"], Y_test=ns["Y_test"])
        record(
            f"{folder}/{name}",
            f"{folder}/{name}.ipynb",
            "executed",
            {"objectives": v[pick], "train_errors": ns["train_errors"][pick], "test_errors": ns["test_errors"][pick]},
            rtol=1e-5,
            note="Every seventh of the 50 upstream weights.",
        )
    ns, v = run(f"{folder}/logistic_regression.ipynb")
    data("ml_logistic", **{k: ns[k] for k in ("X", "Y", "X_test", "Y_test")})
    record(
        f"{folder}/logistic_regression",
        f"{folder}/logistic_regression.ipynb",
        "executed",
        {"objectives": v[::11]},
        rtol=1e-5,
        note="Every eleventh of the 100 upstream weights.",
    )
    ns, v = run(f"{folder}/svm.ipynb")
    data("ml_svm", **{k: ns[k] for k in ("X", "Y", "X_test", "beta_true")})
    record(
        f"{folder}/svm",
        f"{folder}/svm.ipynb",
        "executed",
        {"objectives": v[::9]},
        note="Every ninth of the 100 upstream weights.",
    )


def small():
    ns, v = run(
        "chebyshev.py",
        replace=[
            ("a1.T*center", "np.array(a1).ravel()@center"),
            ("a2.T*center", "np.array(a2).ravel()@center"),
            ("a3.T*center", "np.array(a3).ravel()@center"),
            ("a4.T*center", "np.array(a4).ravel()@center"),
        ],
        stop_after=1,
    )
    record("chebyshev", "chebyshev.py", "executed", {"objective": v[0], "center": ns["center"].value}, atol=1e-5)

    np2 = [
        ("cvxopt.matrix(", "np_matrix("),
        (
            "import cvxopt",
            "import cvxopt, numpy as np\nnp_matrix = lambda v, s: np.array(v, float).reshape(s[::-1]).T.squeeze()",
        ),
        ("cvxopt.normal(m,n)", "np.array(cvxopt.normal(m,n))"),
        ("cvxopt.normal(n,m)", "np.array(cvxopt.normal(n,m))"),
        ("cvxopt.normal(m,1)", "np.array(cvxopt.normal(m,1)).ravel()"),
        ("cvxopt.normal(n)", "np.array(cvxopt.normal(n)).ravel()"),
    ]
    ns, v = run("deadzone.py", replace=np2, stop_after=1)
    data("deadzone", A=ns["A"], b=ns["b"])
    record("deadzone", "deadzone.py", "executed", {"objective": v[0]})
    ns, v = run("ex_4_3.py", replace=np2, stop_after=1)
    record("ex_4_3", "ex_4_3.py", "executed", {"objective": v[0], "x": ns["x"].value}, rtol=1e-5, atol=1e-5)
    ns, v = run("ex_5_1.py", replace=[("quad_form(x,1)", "x**2")], stop_after=50)
    record("ex_5_1", "ex_5_1.py", "executed", {"objectives": v[:50]}, rtol=1e-5)
    ns, v = run("ex_5_33.py", replace=np2, stop_after=41)
    data("ex_5_33", **{k: ns[k] for k in "Abd"})
    record("ex_5_33", "ex_5_33.py", "executed", {"objectives": v[:41]}, atol=1e-5)
    ns, v = run("ex_tr_inv.py", stop_after=1)
    record("ex_tr_inv", "ex_tr_inv.py", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run("lasso.py", replace=np2, stop_after=100)
    data("lasso", A=ns["A"], b=ns["b"])
    record(
        "lasso",
        "lasso.py",
        "executed",
        {"objectives": v[:100:9]},
        rtol=1e-5,
        note="Every ninth of the 100 upstream weights.",
    )
    ns, v = run("matrix_games_LP.py", replace=np2, stop_after=2)
    data("matrix_games", P=ns["P"])
    record("matrix_games_lp", "matrix_games_LP.py", "executed", {"player_1": v[0], "player_2": v[1]})
    ns, v = run("feasibility.py")
    data("feasibility", A=ns["A"], b=ns["b"])
    record(
        "feasibility",
        "feasibility.py",
        "executed",
        {"feasible": bool(np.isfinite(v[1]))},
        note="Any wide random system is feasible, so an infeasible variant is not part of the reference.",
    )
    ns, v = run("norm_approx.py", replace=np2)
    data("norm_approx", A=ns["A"], b=ns["b"])
    record(
        "norm_approx",
        "norm_approx.py",
        "executed",
        {k: ns[k] for k in ("opt1", "opt2", "opt3", "opt4", "opt5")},
        rtol=1e-5,
    )
    ns, v = run("penalty_comp_cvx.py", replace=np2, stop_after=3)
    data("penalty_comp", A=ns["A"], b=ns["b"])
    record("penalty_comp_cvx", "penalty_comp_cvx.py", "executed", {"l1": v[0], "l2": v[1], "deadzone": v[2]}, rtol=1e-5)
    ns, v = run("tsp_mip.py", stop_after=1, replace=[("Minimize(sum(", 'Minimize(__import__("cvxpy").sum(')])
    data("tsp_mip", distances=ns["distances"])
    record("tsp_mip", "tsp_mip.py", "executed", {"objective": v[0]})


if __name__ == "__main__":
    save("scripts", [flows, machine_learning, small])
