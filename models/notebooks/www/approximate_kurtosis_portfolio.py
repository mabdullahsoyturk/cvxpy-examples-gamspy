"""Portfolio with an approximation of the kurtosis (notebooks/WWW/Approximate Kurtosis Portfolio.ipynb).

The matrices B come from the 28 eigenvectors that upstream keeps of the rearranged fourth moment matrix. The SDP
constraint X >= x x' is written as X = x x' + L L' and the NLP is solved locally. The prices are synthetic.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_approximate_kurtosis.npz")
SCALE = 1e4


def solve():
    B = DATA["B"]
    size = B.shape[1]
    m = gp.Container()
    k = gp.Set(m, "k", records=range(len(B)), description="eigenvectors")
    i = gp.Set(m, "i", records=range(size), description="assets")
    j, h = gp.Alias(m, "j", i), gp.Alias(m, "h", i)
    b = gp.Parameter(m, "b", domain=[k, i, j], records=SCALE * B)
    x = gp.Variable(m, "x", type="positive", domain=i)
    x.l[i] = 1 / size
    factor = gp.Variable(m, "factor", domain=[i, h], description="lower triangular factor L")
    factor.fx[i, h].where[gp.Ord(h) > gp.Ord(i)] = 0
    factor.l[i, h].where[gp.Ord(h) <= gp.Ord(i)] = 0.01
    lifted = gp.Variable(m, "lifted", domain=[i, j], description="X")
    g = gp.Variable(m, "g", domain=k)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) == 1
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[i, j] = lifted[i, j] == x[i] * x[j] + gp.Sum(
        h.where[(gp.Ord(h) <= gp.Ord(i)) & (gp.Ord(h) <= gp.Ord(j))], factor[i, h] * factor[j, h]
    )
    trace = gp.Equation(m, "trace", domain=k)
    trace[k] = g[k] == gp.Sum([i, j], b[k, i, j] * lifted[j, i])
    model = gp.Model(
        m,
        "kurtosis",
        equations=[budget, psd, trace],
        problem="NLP",
        sense="min",
        objective=gp.math.sqrt(gp.Sum(k, gp.math.sqr(g[k]))),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": 1000 * model.objective_value / SCALE}


if __name__ == "__main__":
    print(solve())
