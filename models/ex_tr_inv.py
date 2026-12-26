"""Trace of the inverse of a positive semidefinite matrix with unit trace (ex_tr_inv.py).

The SDP is solved as an NLP with X = L L': the trace of X is the squared Frobenius norm of the lower triangular L,
and the trace of its inverse is the squared Frobenius norm of M = inv(L). It is solved locally.
"""

import gamspy as gp

SIZE = 5


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(SIZE))
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    lower = gp.Set(m, "lower", domain=[i, j])
    lower[i, j] = gp.Ord(i) >= gp.Ord(j)
    factor = gp.Variable(m, "factor", domain=[i, j], description="L")
    inverse = gp.Variable(m, "inverse", domain=[i, j], description="M")
    factor.lo[i, i] = 1e-3
    factor.l[i, i] = 0.1 + 0.1 * gp.Ord(i)
    factor.l[i, j].where[gp.Ord(i) > gp.Ord(j)] = 0.05
    inverse.l[i, i] = 1 / factor.l[i, i]

    trace = gp.Equation(m, "trace")
    trace[...] = gp.Sum(lower[i, j], gp.math.sqr(factor[i, j])) == 1
    invert = gp.Equation(m, "invert", domain=[i, j])
    invert[lower[i, j]] = (
        gp.Sum(k.where[lower[i, k] & lower[k, j]], factor[i, k] * inverse[k, j])
        == gp.Number(1).where[gp.Ord(i) == gp.Ord(j)]
    )
    model = gp.Model(
        m,
        "trace_inverse",
        equations=[trace, invert],
        problem="NLP",
        sense="min",
        objective=gp.Sum(lower[i, j], gp.math.sqr(inverse[i, j])),
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
