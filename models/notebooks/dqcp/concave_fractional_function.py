"""Maximum of a concave fractional function (notebooks/dqcp/concave_fractional_function.ipynb).

Upstream bisects on the value; here the quasiconcave function is maximized directly as an NLP.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.lo[...] = 1e-6
    x.l[...] = 1
    model = gp.Model(m, "fraction", problem="NLP", sense="max", objective=gp.math.sqrt(x) / gp.math.exp(x))
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # quasiconcave
    return {"objective": model.objective_value, "x": x.toValue()}


if __name__ == "__main__":
    print(solve())
