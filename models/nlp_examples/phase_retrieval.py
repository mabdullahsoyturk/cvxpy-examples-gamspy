"""Phase retrieval from magnitudes (nlp_examples/phase_retrieval.ipynb).

A signal of length 12 instead of 64. The L1 norm is split into positive and negative parts. The measurements are free
of noise, so a solution with deviation zero is global; random starts are tried until one is found.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "nlp_phase_retrieval.npz")
STARTS = 20


def solve():
    A, B = DATA["A_real"], DATA["A_imag"]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(A.shape[0]), description="measurements")
    j = gp.Set(m, "j", records=range(A.shape[1]), description="entries of the signal")
    a_re = gp.Parameter(m, "a_re", domain=[i, j], records=A)
    a_im = gp.Parameter(m, "a_im", domain=[i, j], records=B)
    y = gp.Parameter(m, "y", domain=i, records=DATA["y"])
    x_re, x_im = gp.Variable(m, "x_re", domain=j), gp.Variable(m, "x_im", domain=j)
    re, im = gp.Variable(m, "re", domain=i), gp.Variable(m, "im", domain=i)
    plus, minus = gp.Variable(m, "plus", "positive", domain=i), gp.Variable(m, "minus", "positive", domain=i)
    real, imaginary = gp.Equation(m, "real", domain=i), gp.Equation(m, "imaginary", domain=i)
    real[i] = re[i] == gp.Sum(j, a_re[i, j] * x_re[j] - a_im[i, j] * x_im[j])
    imaginary[i] = im[i] == gp.Sum(j, a_im[i, j] * x_re[j] + a_re[i, j] * x_im[j])
    deviation = gp.Equation(m, "deviation", domain=i)
    deviation[i] = plus[i] - minus[i] == gp.math.sqr(re[i]) + gp.math.sqr(im[i]) - gp.math.sqr(y[i])
    model = gp.Model(
        m, "phase", equations=m.getEquations(), problem="NLP", sense="min", objective=gp.Sum(i, plus[i] + minus[i])
    )
    best = np.inf
    for _ in range(STARTS):
        x_re.l[j] = gp.math.uniform(0, 1)
        x_im.l[j] = gp.math.uniform(0, 1)
        re.l[i] = gp.Sum(j, a_re[i, j] * x_re.l[j] - a_im[i, j] * x_im.l[j])
        im.l[i] = gp.Sum(j, a_im[i, j] * x_re.l[j] + a_re[i, j] * x_im.l[j])
        model.solve(solver="CONOPT")
        if model.status == gp.ModelStatus.OptimalLocal:
            best = min(best, model.objective_value)
        if best < 1e-6:
            break
    return {"objective": best}


if __name__ == "__main__":
    print(solve())
