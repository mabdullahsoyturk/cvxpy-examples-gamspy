"""Lightest truss with bounded compliance (engineering_design/truss_topology_design.py).

Upstream writes the compliance limit as a linear matrix inequality. By the principle of minimum complementary energy
the compliance is the minimum of sum(length * force^2 / area) over bar forces in equilibrium with the load, so the
SDP is the same as the convex program below with one epigraph variable per bar.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "truss.npz")
MULTIPLES = [2, 3, 5, 10, 20]
AREA_MIN, AREA_MAX = 1e-4, 1


def solve():
    directions = DATA["directions"]
    m = gp.Container()
    b = gp.Set(m, "b", records=range(directions.shape[0]), description="candidate bars")
    d = gp.Set(m, "d", records=range(directions.shape[1]), description="free degrees of freedom")
    length = gp.Parameter(m, "length", domain=b, records=DATA["lengths"])
    direction = gp.Parameter(m, "direction", domain=[b, d], records=directions)
    load = gp.Parameter(m, "load", domain=d, records=DATA["f"])
    limit = gp.Parameter(m, "limit", description="compliance limit")

    area = gp.Variable(m, "area", domain=b)
    area.lo[b] = AREA_MIN
    area.up[b] = AREA_MAX
    area.l[b] = AREA_MAX
    force = gp.Variable(m, "force", domain=b)
    energy = gp.Variable(m, "energy", type="positive", domain=b)
    equilibrium = gp.Equation(m, "equilibrium", domain=d)
    equilibrium[d] = gp.Sum(b, direction[b, d] * force[b]) == load[d]
    define = gp.Equation(m, "define", domain=b)
    define[b] = energy[b] * area[b] >= length[b] * gp.math.sqr(force[b])
    compliance = gp.Equation(m, "compliance")
    compliance[...] = gp.Sum(b, energy[b]) <= limit

    solid = gp.Model(
        m,
        "solid",
        equations=[equilibrium],
        problem="QCP",
        sense="min",
        objective=gp.Sum(b, length[b] * gp.math.sqr(force[b])),
    )
    design = gp.Model(
        m,
        "design",
        equations=[equilibrium, define, compliance],
        problem="QCP",
        sense="min",
        objective=gp.Sum(b, length[b] * area[b]),
    )
    solid.solve(solver="CONOPT")
    assert solid.status == gp.ModelStatus.OptimalLocal  # convex QP
    energy.l[b] = length[b] * gp.math.sqr(force.l[b])
    weights = []
    for multiple in MULTIPLES:
        limit[...] = multiple * solid.objective_value
        design.solve(solver="CONOPT")
        assert design.status == gp.ModelStatus.OptimalLocal  # convex
        weights.append(design.objective_value)
    return {"weights": weights, "solid_compliance": solid.objective_value}


if __name__ == "__main__":
    print(solve())
