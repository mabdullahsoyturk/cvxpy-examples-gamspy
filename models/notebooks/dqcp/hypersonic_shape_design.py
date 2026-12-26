"""Wedge angle of least drag for a vehicle around a rectangle (notebooks/dqcp/hypersonic_shape_design.ipynb).

The variable is the cosine of the angle. Upstream bisects; here the problem is solved directly as an NLP.
"""

import gamspy as gp

HEIGHT = 0.05
WIDTH = 0.65


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.lo[...] = 0.01
    x.up[...] = 0.99999
    x.l[...] = 0.9
    fits = gp.Equation(m, "fits")
    fits[...] = HEIGHT / x <= (1 - WIDTH) * gp.math.sqrt(1 - gp.math.sqr(x))
    drag = gp.math.sqrt(1 / gp.math.sqr(x) - 1)
    model = gp.Model(m, "wedge", equations=[fits], problem="NLP", sense="min", objective=drag)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # quasiconvex
    return {"objective": model.objective_value, "width": x.toValue()}


if __name__ == "__main__":
    print(solve())
