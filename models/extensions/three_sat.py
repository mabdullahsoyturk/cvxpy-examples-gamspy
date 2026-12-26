"""Random 3-SAT instance with 250 variables and 750 clauses (extensions/three_sat.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "three_sat.npz")


def solve():
    variables, negated = DATA["variables"], DATA["negated"]
    literals = [
        (c, v, -1 if flip else 1)
        for c, (names, flips) in enumerate(zip(variables.tolist(), negated.tolist()))
        for v, flip in zip(names, flips)
    ]
    m = gp.Container()
    c = gp.Set(m, "c", records=range(len(variables)), description="clauses")
    v = gp.Set(m, "v", records=range(250), description="logical variables")
    sign = gp.Parameter(m, "sign", domain=[c, v], records=literals, description="1, or -1 if negated")
    x = gp.Variable(m, "x", type="binary", domain=v)
    clause = gp.Equation(m, "clause", domain=c)
    clause[c] = gp.Sum(v.where[sign[c, v] > 0], x[v]) + gp.Sum(v.where[sign[c, v] < 0], 1 - x[v]) >= 1
    model = gp.Model(m, "three_sat", equations=[clause], problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    truth = x.toDense() > 0.5
    return {"satisfied": int(np.sum(np.any(truth[variables] != negated.astype(bool), axis=1)))}


if __name__ == "__main__":
    print(solve())
