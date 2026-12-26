"""Box of largest volume with limited wall and floor area (notebooks/dgp/max_volume_box.ipynb).

Solved in the logarithms of the lengths, so the marginals are relative sensitivities of the volume.
"""

import math

import gamspy as gp

WALL, FLOOR = 100, 10


def solve():
    m = gp.Container()
    h, w, d = (gp.Variable(m, name) for name in ("h", "w", "d"))
    wall, floor = gp.Equation(m, "wall"), gp.Equation(m, "floor_area")
    wall[...] = gp.math.log(2 * (gp.math.exp(h + w) + gp.math.exp(h + d))) <= math.log(WALL)
    floor[...] = w + d <= math.log(FLOOR)
    ratios = []
    for name, ratio in (("height", h - w), ("depth", d - w)):
        low, high = gp.Equation(m, f"{name}_low"), gp.Equation(m, f"{name}_high")
        low[...] = ratio >= math.log(0.5)
        high[...] = ratio <= math.log(2)
        ratios += [low, high]
    model = gp.Model(m, "box", equations=[wall, floor, *ratios], problem="NLP", sense="max", objective=h + w + d)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {
        "objective": math.exp(model.objective_value),
        "h": math.exp(h.toValue()),
        "wall_sensitivity": wall.records["marginal"][0],
        "floor_sensitivity": floor.records["marginal"][0],
    }


if __name__ == "__main__":
    print(solve())
