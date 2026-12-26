"""Reference values for the models of notebooks/WWW.

python oracle/www.py <checkout of cvxpy/examples> [function ...]
"""

import sys
import types
from unittest.mock import MagicMock

import numpy as np
from _common import data, record, run, save
from scipy.optimize import minimize

WWW = "notebooks/WWW"
SYNTHETIC = "The upstream prices are downloaded and not bundled; both sides use the same synthetic returns."


def returns(days, assets, seed):
    """Fat-tailed daily returns with a common factor."""
    rng = np.random.default_rng(seed)
    market = 0.007 * rng.standard_t(4, size=(days, 1))
    own = 0.009 * rng.standard_t(4, size=(days, assets)) * rng.uniform(0.6, 1.6, assets)
    return rng.uniform(0.0004, 0.0016, assets) + market * rng.uniform(0.4, 1.4, assets) + own


def finance(name, days, stop_after, replace=()):
    """Run a portfolio notebook with a stub of yfinance that serves synthetic prices."""
    import pandas as pd

    def download(assets, start, end):
        change = returns(days, len(assets), seed=7)
        prices = 100 * np.vstack([np.ones(len(assets)), np.cumprod(1 + change, axis=0)])
        return pd.DataFrame(prices, columns=pd.MultiIndex.from_product([["Adj Close"], assets]))

    sys.modules["yfinance"] = types.SimpleNamespace(download=download, pdr_override=lambda: None)
    replace = [("display(Y.head())", "pass"), ("display(", "id("), *replace]
    return run(f"{WWW}/{name}.ipynb", stop_after=stop_after, replace=replace)


def portfolios():
    ns, v = finance("Entropic Portfolio", 250, 2)
    data("www_entropic", Y=ns["returns"])
    record(
        "notebooks/www/entropic_portfolio",
        f"{WWW}/Entropic Portfolio.ipynb",
        "executed",
        {"evar": v[0], "edar_ratio": v[1]},
        rtol=1e-5,
        note=SYNTHETIC,
    )

    ns, v = finance("Relativistic Value at Risk Portfolio", 250, 1)
    data("www_relativistic", Y=ns["returns"])
    record(
        "notebooks/www/relativistic_value_at_risk_portfolio",
        f"{WWW}/Relativistic Value at Risk Portfolio.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note=SYNTHETIC,
    )

    ns, v = finance("Kurtosis Portfolio", 500, 1)
    data("www_kurtosis", Y=ns["Y"].to_numpy())
    record(
        "notebooks/www/kurtosis_portfolio",
        f"{WWW}/Kurtosis Portfolio.ipynb",
        "executed",
        {"objective": v[0], "x": ns["x"].value.ravel()},
        rtol=1e-5,
        atol=2e-4,
        note=SYNTHETIC + " The weights are less sharply determined than the optimum.",
    )

    ns, v = finance("Approximate Kurtosis Portfolio", 500, 1)
    data("www_approximate_kurtosis", B=np.array(ns["Bi"]))
    record(
        "notebooks/www/approximate_kurtosis_portfolio",
        f"{WWW}/Approximate Kurtosis Portfolio.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note=SYNTHETIC,
    )

    ns, v = finance("SOC Portfolio", 1000, 8)
    data("www_soc", mu=ns["mu"].ravel(), sigma=ns["sigma"])
    record(
        "notebooks/www/soc_portfolio",
        f"{WWW}/SOC Portfolio.ipynb",
        "executed",
        {"min_variance": v[0], "max_return": v[2], "min_deviation": v[4], "max_return_cone": v[6]},
        rtol=1e-5,
        note=SYNTHETIC,
    )

    sys.modules["mosek"] = MagicMock()
    ns, v = run(
        f"{WWW}/Gini Portfolio.ipynb",
        replace=[("sizes = [100]", "sizes = [20]"), ("T = [200, 500, 700, 1000]", "T = [100]"), ("display(", "id(")],
    )
    assert len(v) == 3
    data("www_gini", Y=ns["returns"])
    record(
        "notebooks/www/gini_portfolio",
        f"{WWW}/Gini Portfolio.ipynb",
        "executed",
        {"Yitzhaki": v[0], "Murray": v[1], "Cajas": v[2]},
        rtol=1e-5,
        note="100 periods and 20 assets instead of 200 to 1000 and 100.",
    )


def basics():
    ns, v = run(f"{WWW}/Channel_capacity_BV4.57.ipynb")
    record(
        "notebooks/www/channel_capacity",
        f"{WWW}/Channel_capacity_BV4.57.ipynb",
        "executed",
        {"objective": ns["C"], "x": ns["x"]},
        atol=1e-5,
    )
    ns, v = run(f"{WWW}/water_filling_BVex5.2.ipynb", stop_after=1)
    record("notebooks/www/water_filling", f"{WWW}/water_filling_BVex5.2.ipynb", "executed", {"objective": v[0]})
    ns, v = run(f"{WWW}/optimal_power_gaussian_channel_BV4.62.ipynb")
    record(
        "notebooks/www/optimal_power_gaussian_channel",
        f"{WWW}/optimal_power_gaussian_channel_BV4.62.ipynb",
        "executed",
        {"objective": ns["utility"]},
        rtol=1e-5,
    )
    ns, v = run(f"{WWW}/maximise_minimum_SINR_BV4.20.ipynb", replace=[("float(alpha.value)", "alpha.value.item()")])
    record(
        "notebooks/www/maximise_minimum_sinr",
        f"{WWW}/maximise_minimum_SINR_BV4.20.ipynb",
        "executed",
        {"lower": np.ravel(ns["l"])[0], "upper": np.ravel(ns["u"])[0]},
        note="Bracket of the bisection at tolerance 0.001.",
    )
    ns, v = run(f"{WWW}/least_squares.ipynb")
    data("www_least_squares", A=ns["A"], b=ns["b"])
    record(
        "notebooks/www/least_squares",
        f"{WWW}/least_squares.ipynb",
        "executed",
        {"objective": v[0], "x": ns["x"].value},
        rtol=1e-5,
    )
    ns, v = run(f"{WWW}/linear_program.ipynb")
    data("www_linear_program", A=ns["A"], b=ns["b"], c=ns["c"])
    record("notebooks/www/linear_program", f"{WWW}/linear_program.ipynb", "executed", {"objective": v[0]})
    ns, v = run(f"{WWW}/quadratic_program.ipynb")
    data("www_quadratic_program", **{k: ns[k] for k in ("P", "q", "G", "h", "A", "b")})
    record("notebooks/www/quadratic_program", f"{WWW}/quadratic_program.ipynb", "executed", {"objective": v[0]})
    ns, v = run(f"{WWW}/socp.ipynb")
    data("www_socp", **{k: np.array(ns[k]) for k in ("f", "A", "b", "c", "d", "F", "g")})
    record("notebooks/www/socp", f"{WWW}/socp.ipynb", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(f"{WWW}/sdp.ipynb")
    data("www_sdp", **{k: np.array(ns[k]) for k in ("C", "A", "b")})
    record("notebooks/www/sdp", f"{WWW}/sdp.ipynb", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(f"{WWW}/mixed_integer_quadratic_program.ipynb")
    data("www_mixed_integer_quadratic_program", A=ns["A"], b=ns["b"])
    record(
        "notebooks/www/mixed_integer_quadratic_program",
        f"{WWW}/mixed_integer_quadratic_program.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
    )
    ns, v = run(f"{WWW}/mTSP_en.ipynb", stop_after=2)
    data("www_mtsp", C=ns["C"])
    record("notebooks/www/mtsp", f"{WWW}/mTSP_en.ipynb", "executed", {"one_salesman": v[0], "three_salesmen": v[1]})
    ns, v = run(f"{WWW}/max_entropy.ipynb")
    data("www_max_entropy", **{k: ns[k] for k in ("A", "b", "F", "g")})
    record("notebooks/www/max_entropy", f"{WWW}/max_entropy.ipynb", "executed", {"objective": v[0]}, rtol=1e-5)
    ns, v = run(f"{WWW}/censored_data.ipynb")
    data("www_censored_data", X=ns["X_ordered"], y=ns["y_ordered"][: ns["M"]], D=ns["D"])
    record(
        "notebooks/www/censored_data",
        f"{WWW}/censored_data.ipynb",
        "executed",
        {"objective": v[0], "c": ns["c_cvx"]},
        rtol=1e-5,
        atol=1e-5,
    )


def design():
    ns, v = run(f"{WWW}/MM.ipynb")
    data("www_mm", A=ns["A"], b=ns["b"])
    record(
        "notebooks/www/mm",
        f"{WWW}/MM.ipynb",
        "executed",
        {"objective": v[0], "augmented_lagrangians": v[1:]},
        rtol=1e-5,
    )
    ns, v = run(
        f"{WWW}/ant_array_min_beamwidth.ipynb",
        replace=[
            ("prob.status == cp.OPTIMAL", "prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)"),
            ("prob.status == cp.INFEASIBLE", "prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE)"),
            ("prob.solve(solver=cp.CVXOPT)", "prob.solve(solver=cp.CVXOPT); statuses.append(prob.status)"),
            ("halfbeam_bot = 1", "halfbeam_bot = 1; statuses = []"),
        ],
    )
    print(ns["statuses"])
    data("www_ant_array", loc=ns["loc"])
    record(
        "notebooks/www/ant_array_min_beamwidth",
        f"{WWW}/ant_array_min_beamwidth.ipynb",
        "executed",
        {"halfbeam": float(ns["halfbeam"]), "objective": v[-1]},
        rtol=1e-4,
    )
    ns, v = run(f"{WWW}/clock_mesh.ipynb", replace=[("npts    = 50", "npts    = 3"), ("[50, 100]", "[]")])
    data("www_clock_mesh", C0=ns["C0"])
    record(
        "notebooks/www/clock_mesh",
        f"{WWW}/clock_mesh.ipynb",
        "executed",
        {"objectives": v},
        rtol=1e-5,
        note="Delays 50, 100 and 150 instead of 50 values in this range.",
    )
    ns, v = run(f"{WWW}/fir_chebychev_design.ipynb")
    record(
        "notebooks/www/fir_chebychev_design",
        f"{WWW}/fir_chebychev_design.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
    )
    ns, v = run(f"{WWW}/min_condition_number_by_scaling.ipynb", replace=[("qcp=True", "qcp=True, eps=1e-8")])
    data("www_min_condition_number", M=ns["M"])
    gram = ns["M"][:, :, None] * ns["M"][:, None, :]

    def coupling(weights):
        a = np.tensordot(np.exp(weights), gram, 1)
        return a[0, 1] / np.sqrt(a[0, 0] * a[1, 1])

    rho = min(
        minimize(coupling, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13}).fun
        for start in np.random.default_rng(0).normal(0, 2, (10, 3))
    )
    record(
        "notebooks/www/min_condition_number_by_scaling",
        f"{WWW}/min_condition_number_by_scaling.ipynb",
        "executed",
        {
            "objective": v[-1],
            "condition_number": ns["evalCond"](ns["M"], ns["Q"], ns["P"]),
            "objective_matrix_inequality": (1 + rho) / (1 - rho),
        },
        rtol=1e-5,
        note="Upstream writes the matrix inequalities elementwise (>= instead of >>). The value with the matrix "
        "inequality follows from the closed form (1 + rho) / (1 - rho) for two columns, minimized over P.",
    )
    ns, v = run(
        f"{WWW}/nonneg_matrix_fact.ipynb",
        replace=[("prob.status != cp.OPTIMAL", "prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)")],
    )
    data("www_nonneg_matrix_fact", A=ns["A"], Y=ns["Y_init"])
    record(
        "notebooks/www/nonneg_matrix_fact",
        f"{WWW}/nonneg_matrix_fact.ipynb",
        "executed",
        {"first_residuals": ns["residual"][:2]},
        rtol=1e-5,
        note="After the first step one row of X is zero, so the next Y is not unique and later residuals depend on "
        "the solver.",
    )
    ns, v = run(f"{WWW}/sparse_covariance_est.ipynb")
    data("www_sparse_covariance", Y=ns["Y"])
    record(
        "notebooks/www/sparse_covariance_est",
        f"{WWW}/sparse_covariance_est.ipynb",
        "executed",
        {"objectives": v},
        rtol=1e-5,
    )
    ns, v = run(
        f"{WWW}/sparse_solution.ipynb",
        replace=[("prob.status != cp.OPTIMAL", "prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)")],
    )
    data("www_sparse_solution", A=ns["A"], b=ns["b"])
    print(ns["nnz_l1"], ns["nnzs_log"], v)
    record(
        "notebooks/www/sparse_solution",
        f"{WWW}/sparse_solution.ipynb",
        "executed",
        {"objective": v[0], "nnz_l1": int(np.sum(abs(ns["x_l1"].value) > 1e-6)), "nnz_log": int(ns["nnzs_log"][-1])},
        rtol=1e-5,
    )


def signals():
    ns, v = run(f"{WWW}/fault_detection.ipynb", replace=[("n = 2000", "n = 500"), ("m = 200", "m = 100")])
    data("www_fault_detection", A=ns["A"], y=ns["y"], tau=ns["tau"].value)
    record(
        "notebooks/www/fault_detection",
        f"{WWW}/fault_detection.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="500 faults and 100 sensors instead of 2000 and 200.",
    )
    rng = np.random.default_rng(3)
    knots = np.concatenate([[0], np.sort(rng.choice(np.arange(20, 380), 7, replace=False)), [399]])
    series = np.interp(np.arange(400), knots, 7 + np.cumsum(rng.normal(0, 0.15, 9))) + rng.normal(0, 0.03, 400)
    ns, v = run(
        f"{WWW}/l1_trend_filter.ipynb",
        stop_after=1,
        replace=[
            ("np.loadtxt(open('data/snp500.txt', 'rb'), delimiter=\",\", skiprows=1)", f"np.array({series.tolist()})"),
            ("np.ones((1, n))", "np.ones(n)"),
        ],
    )
    data("www_l1_trend_filter", y=ns["y"])
    record(
        "notebooks/www/l1_trend_filter",
        f"{WWW}/l1_trend_filter.ipynb",
        "executed",
        {"objective": v[0]},
        rtol=1e-5,
        note="Synthetic series of 400 points; the index levels used upstream are not redistributed.",
    )
    ns, v = run(f"{WWW}/robust_kalman.ipynb", replace=[("n = 1000", "n = 200")])
    data("www_robust_kalman", y=ns["y"])
    record(
        "notebooks/www/robust_kalman",
        f"{WWW}/robust_kalman.ipynb",
        "executed",
        {"kalman": v[0], "robust": v[1]},
        rtol=1e-5,
        note="200 time steps instead of 1000.",
    )
    name = "alt_versions/kalman_sparse_input"
    ns, v = run(
        f"{WWW}/{name}.ipynb",
        replace=[
            ("n = 1000", "n = 200"),
            ("cvx.Variable(4,n)", "cvx.Variable((4,n))"),
            ("cvx.Variable(2,n)", "cvx.Variable((2,n))"),
            ("y = noise_level", "ys.append(y); y = noise_level"),
            ("xtrue = x.copy()", "xtrue = x.copy(); ys = []; y = None"),
        ],
    )
    ys = [ns["ys"][1], ns["ys"][2], ns["y"]]
    data("www_kalman_sparse_input", y_noise=ys[0], y_outliers=ys[1], y_missing=ys[2], present=ns["inds"])
    record(
        "notebooks/www/kalman_sparse_input",
        f"{WWW}/{name}.ipynb",
        "executed",
        {"noise": v[0], "outliers": v[1], "missing": v[2]},
        rtol=1e-5,
        note="200 time steps instead of 1000.",
    )

    size = 24
    r, c = np.mgrid[:size, :size]
    grey = 0.2 + 0.5 * ((r - 9) ** 2 + (c - 13) ** 2 <= 40) + 0.25 * (r > 17)
    corrupted = np.where((abs(r - c) <= 1) | (abs(r + c - 20) <= 1), 0.0, grey)
    color = np.stack([grey, 0.9 - 0.6 * (c > 11), 0.1 + 0.7 * (abs(r - 12) + abs(c - 8) <= 7)], axis=2)
    images = {"loki512.png": grey, "loki512_corrupted.png": corrupted, "loki512color.png": color}
    sys.modules["matplotlib.pyplot"].imread = lambda path: images[str(path).split("/")[-1]]
    ns, v = run(f"{WWW}/tv_inpainting.ipynb")
    data(
        "www_tv_inpainting",
        grey=grey,
        damaged=(corrupted != grey).astype(int),
        color=color,
        present=ns["known"][:, :, 0].astype(int),
    )
    record(
        "notebooks/www/tv_inpainting",
        f"{WWW}/tv_inpainting.ipynb",
        "executed",
        {"grey": v[0], "color": v[1]},
        rtol=1e-5,
        note="Synthetic 24x24 images; the upstream pictures are not redistributed.",
    )


def security():
    silent = [
        (
            "def showPaths(",
            "showPaths = lambda *a, **k: [__import__('unittest.mock').mock.MagicMock()] * 2\ndef unused(",
        )
    ]
    ns, v = run(
        f"{WWW}/interdiction.ipynb",
        replace=[
            *silent,
            (
                "nu = np.array(nu.value).flatten()\nr",
                "first = dict(A=A, b=b, a=a, B=B)\nnu = np.array(nu.value).flatten()\nr",
            ),
        ],
    )
    print(v)
    first = ns["first"]
    data(
        "www_interdiction",
        A=first["A"],
        b=first["b"],
        a=first["a"],
        B=first["B"],
        A2=ns["A"],
        b2=ns["b"],
        effect=ns["edgeVals"],
    )
    record(
        "notebooks/www/interdiction",
        f"{WWW}/interdiction.ipynb",
        "executed",
        {"path": v[0], "allocation": v[1], "path_after": v[2], "guards": v[3]},
        rtol=1e-5,
        note="The second reweighting round is not compared, it depends on which optimum the first one returns.",
    )
    ns, v = run(f"{WWW}/parade_route.ipynb")
    print(v)
    data("www_parade_route", A=ns["A"])
    record("notebooks/www/parade_route", f"{WWW}/parade_route.ipynb", "executed", {"first_round": v[0]}, rtol=1e-5)

    ns, v = run(f"{WWW}/equitable_allocation.ipynb")
    data("www_equitable_allocation", cost=ns["cost"])
    record(
        "notebooks/www/equitable_allocation",
        f"{WWW}/equitable_allocation.ipynb",
        "executed",
        {
            "objectives": v[:5],
            "floors": v[5:16],
            "powers": v[16:23],
            "offsets": v[23:29],
            "infeasible": bool(np.isinf(v[29])),
        },
        rtol=1e-5,
    )


if __name__ == "__main__":
    save("www", [portfolios, basics, design, signals, security])
