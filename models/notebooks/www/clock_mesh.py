"""Sizing of a clock mesh with a bound on the dominant time constant (notebooks/WWW/clock_mesh.ipynb).

The matrix inequality delay * G - C >= 0 is written as L L'. The matrix only couples neighbours of the 5 x 5 grid, so
it is banded and its Cholesky factor has the same band; the NLP is solved locally. Three delays instead of 50.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

C0 = np.load(Path(__file__).resolve().parents[3] / "data" / "www_clock_mesh.npz")["C0"]
DIM = 4
SIDE = DIM + 1
BETA, ALPHA, DRIVER, WIDTH_MAX = 0.5, 1, 1, 1


def solve():
    nodes = range(SIDE**2)
    wires = [(v, v + 1) for v in nodes if v % SIDE < DIM] + [(v, v + SIDE) for v in nodes if v + SIDE < SIDE**2]
    m = gp.Container()
    i = gp.Set(m, "i", records=nodes, description="nodes of the grid, column by column")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    e = gp.Set(m, "e", records=range(len(wires)), description="wires")
    end = gp.Parameter(
        m,
        "end",
        domain=[e, i],
        records=[(w, v, s) for w, pair in enumerate(wires) for v, s in zip(pair, (1, -1))],
        description="1 and -1 at the two ends of a wire",
    )
    load = gp.Parameter(m, "load", domain=i, records=C0.ravel(order="F"), description="capacitance of the node")
    driver = gp.Parameter(m, "driver", domain=i, records=[(v, DRIVER) for v in nodes if v % SIDE == DIM // 2])
    delay = gp.Parameter(m, "delay")
    band = gp.Set(m, "band", domain=[i, j], description="lower band of the matrix")
    band[i, j] = (gp.Ord(i) >= gp.Ord(j)) & (gp.Ord(i) - gp.Ord(j) <= SIDE)

    width = gp.Variable(m, "width", type="positive", domain=e)
    width.up[e] = WIDTH_MAX
    width.l[e] = WIDTH_MAX
    factor = gp.Variable(m, "factor", domain=[i, j], description="Cholesky factor")
    factor.lo[i, i] = 0
    factor.l[i, i] = 10
    conductance = ALPHA * gp.Sum(e, end[e, i] * end[e, j] * width[e]) + driver[i].where[gp.Ord(i) == gp.Ord(j)]
    capacitance = (load[i] + BETA * gp.Sum(e.where[end[e, i]], width[e])).where[gp.Ord(i) == gp.Ord(j)]
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[band[i, j]] = delay * conductance - capacitance == gp.Sum(
        k.where[band[i, k] & band[j, k]], factor[i, k] * factor[j, k]
    )
    total = gp.Sum(i, load[i]) + 2 * BETA * gp.Sum(e, width[e])
    model = gp.Model(m, "mesh", equations=[psd], problem="NLP", sense="min", objective=total)
    objectives = []
    for value in (50, 100, 150):
        delay[...] = value
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        objectives.append(model.objective_value)
    return {"objectives": objectives}


if __name__ == "__main__":
    print(solve())
