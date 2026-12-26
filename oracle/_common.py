"""Helpers to execute upstream notebooks and scripts and to record their optimal values.

The code is run as it is, apart from: plotting, cvxopt solver options and process pools are replaced by stubs;
Python 2 print statements are dropped; the solver is Clarabel with tight tolerances (HiGHS or SCIP for integer
problems); and the replacements listed at each call. Scripts that draw unseeded data are run with seed 0.
"""

import ast
import contextlib
import io
import json
import multiprocessing
import os
import random
import re
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
TIGHT = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}
solves = []
limit = [None]  # number of solves after which the running script is stopped
cases = {}
qcp_solver = [cp.CLARABEL]  # solver of the feasibility problems in a bisection
warnings.filterwarnings("ignore")


class Finished(Exception):
    pass


class Pool:
    def __init__(self, *args, **kwargs):
        pass

    def map(self, f, items):
        return [f(item) for item in items]

    def close(self):
        pass

    join = close


for _name in (
    "matplotlib",
    "matplotlib.pyplot",
    "matplotlib.ticker",
    "matplotlib.cm",
    "matplotlib.patches",
    "matplotlib.cbook",
    "pylab",
    "mpl_toolkits",
    "cProfile",
    "pstats",
):
    sys.modules[_name] = MagicMock()
sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]


def _subplots(rows=1, columns=1, **kwargs):
    axes = MagicMock()
    axes.__iter__.side_effect = lambda: iter([MagicMock() for _ in range(rows * columns)])
    return MagicMock(), axes


sys.modules["matplotlib.pyplot"].subplots = _subplots
multiprocessing.Pool = Pool

_solve = cp.Problem.solve


def solve(self, *args, **kwargs):
    keep = {k: v for k, v in kwargs.items() if k in ("gp", "qcp", "requires_grad", "low", "high", "eps")}
    if keep.get("requires_grad"):
        value = _solve(self, **keep)
    elif keep.get("qcp"):
        cp.Problem.solve = _solve  # the bisection solves its feasibility problems with the same method
        try:
            value = _solve(self, solver=qcp_solver[0], **keep)
        finally:
            cp.Problem.solve = solve
    elif self.is_mixed_integer():
        quadratic = not self.objective.args[0].is_pwl()
        value = _solve(self, solver=cp.SCIP if quadratic else cp.HIGHS, **({} if quadratic else {"mip_rel_gap": 0}))
    else:
        value = _solve(self, solver=cp.CLARABEL, **TIGHT, **keep)
    solves.append(value)
    if len(solves) == limit[0]:
        raise Finished
    return value


cp.Problem.solve = solve
cp.Expression.__abs__ = lambda self: cp.abs(self)  # accepted by the CVXPY version of the old scripts


def cells(rel):
    """Code cells of a notebook (format 3 or 4), or the whole text of a script."""
    text = (UPSTREAM / rel).read_text()
    if not rel.endswith(".ipynb"):
        return [text]
    notebook = json.loads(text)
    blocks = notebook.get("cells") or [c for w in notebook["worksheets"] for c in w["cells"]]
    sources = [c.get("source", c.get("input", "")) for c in blocks if c["cell_type"] == "code"]
    return ["".join(s) for s in sources]


def run(rel, replace=(), upto=None, skip=(), until=None, stop_after=None, seed=0):
    """Execute a notebook or script; returns its namespace and the list of optimal values."""
    solves.clear()
    limit[0] = stop_after
    np.random.seed(seed)
    random.seed(seed)
    with contextlib.suppress(ImportError):
        import cvxopt

        cvxopt.setseed(seed + 1)
    namespace = {"__name__": "__main__"}
    folder = (UPSTREAM / rel).parent
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    try:
        for n, source in enumerate(cells(rel)[:upto]):
            if n in skip:
                continue
            if until and until in source:
                source = source[: source.index(until)]
            for old, new in replace:
                source = source.replace(old, new)
            lines = [line for line in source.split("\n") if not re.match(r"[%!]", line)]
            source = "\n".join(re.sub(r"^(\s*)print\s+[^(\s=].*$", r"\1pass", line) for line in lines)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(ast.parse(source), f"{rel}[{n}]", "exec"), namespace)
    except Finished:
        pass
    finally:
        limit[0] = None
        sys.path.pop(0)
    return namespace, list(solves)


def data(name, **arrays):
    arrays = {k: np.asarray(v, dtype=None if np.asarray(v).dtype.kind in "iub" else float) for k, v in arrays.items()}
    np.savez_compressed(ROOT / "data" / f"{name}.npz", **arrays)


def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v


def record(model, source, kind, expected, **extra):
    cases[f"models/{model}.py"] = {"source": source, "kind": kind, **extra, "expected": plain(expected)}
    print(model, str(cases[f"models/{model}.py"]["expected"])[:110], flush=True)


def save(part, functions):
    """Run the reference functions (all, or those named on the command line) and update expected_<part>.json."""
    path = ROOT / "oracle" / f"expected_{part}.json"
    if path.exists():
        cases.update(json.loads(path.read_text()))
    names = sys.argv[2:]
    for f in functions:
        if not names or f.__name__ in names:
            f()
            path.write_text(json.dumps(cases, indent=2) + "\n")
