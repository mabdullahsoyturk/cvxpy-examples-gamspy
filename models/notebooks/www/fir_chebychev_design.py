"""Chebyshev design of an FIR filter with a given frequency response (notebooks/WWW/fir_chebychev_design.ipynb)."""

import gamspy as gp
import numpy as np

TAPS = 20
DELAY = 8.25


def solve():
    m = gp.Container()
    w = gp.Set(m, "w", records=range(15 * TAPS), description="frequencies")
    n = gp.Set(m, "n", records=range(TAPS), description="filter taps")
    frequency = gp.Parameter(m, "frequency", domain=w)
    frequency[w] = np.pi * (gp.Ord(w) - 1) / (gp.Card(w) - 1)
    h = gp.Variable(m, "h", domain=n)
    re, im = gp.Variable(m, "re", domain=w), gp.Variable(m, "im", domain=w)
    largest = gp.Variable(m, "largest", description="largest squared deviation")
    real, imaginary = gp.Equation(m, "real", domain=w), gp.Equation(m, "imaginary", domain=w)
    real[w] = re[w] == (
        gp.Sum(n, gp.math.cos(frequency[w] * (gp.Ord(n) - 1)) * h[n]) - gp.math.cos(DELAY * frequency[w])
    )
    imaginary[w] = im[w] == (
        gp.Sum(n, -gp.math.sin(frequency[w] * (gp.Ord(n) - 1)) * h[n]) + gp.math.sin(DELAY * frequency[w])
    )
    bound = gp.Equation(m, "bound", domain=w)
    bound[w] = gp.math.sqr(re[w]) + gp.math.sqr(im[w]) <= largest
    model = gp.Model(m, "fir", equations=m.getEquations(), problem="QCP", sense="min", objective=1 * largest)
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
