"""Eigenvalue bound over positive semidefinite, nonnegative matrices (sdp.py).

The upstream text describes the nearest matrix in the Frobenius norm, but the code minimizes
lambda_max(P) - lambda_min(P - Z); the code is followed here. The eigenvalues are bounded with positive semidefinite
matrices, written as L L', and the NLP is solved locally.
"""

import gamspy as gp
import numpy as np
from _psd import gram

P = np.array([[4, 1, 3], [1, 3.5, 0.8], [3, 0.8, 1]])


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3))
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    p = gp.Parameter(m, "p", domain=[i, j], records=P)
    z = gp.Variable(m, "z", type="positive", domain=[i, j])
    largest = gp.Variable(m, "largest", description="upper bound on the eigenvalues of P")
    smallest = gp.Variable(m, "smallest", description="lower bound on the eigenvalues of P - Z")
    identity = gp.Number(1).where[gp.Ord(i) == gp.Ord(j)]
    lower = gp.Ord(i) >= gp.Ord(j)
    symmetric = gp.Equation(m, "symmetric", domain=[i, j])
    symmetric[i, j].where[~lower] = z[i, j] == z[j, i]
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[i, j].where[lower] = z[i, j] == gram(m, "z_factor", i, j, k)
    above, below = gp.Equation(m, "above", domain=[i, j]), gp.Equation(m, "below", domain=[i, j])
    above[i, j].where[lower] = largest * identity - p[i, j] == gram(m, "upper_factor", i, j, k)
    below[i, j].where[lower] = p[i, j] - z[i, j] - smallest * identity == gram(m, "lower_factor", i, j, k)
    model = gp.Model(
        m, "eigenvalues", equations=m.getEquations(), problem="NLP", sense="min", objective=largest - smallest
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
