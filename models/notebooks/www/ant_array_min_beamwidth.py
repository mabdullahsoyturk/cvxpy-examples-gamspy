"""Narrowest beam of an antenna array with bounded side lobes (notebooks/WWW/ant_array_min_beamwidth.ipynb).

Bisection over whole degrees as upstream. Each trial minimizes the largest side lobe, so it is feasible if the optimum
is at most the limit; upstream solves a feasibility problem. The angles run from 1 to 360 degrees, so the response is
fixed at 1 degree although the target is 0 degrees, as upstream.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[3] / "data" / "www_ant_array.npz")
LIMIT = 10 ** (-20 / 20)
START = 50


def solve():
    loc = DATA["loc"]
    angles = np.arange(1, 361)
    radians = np.pi * angles / 180
    phase = 2 * np.pi * (np.outer(np.cos(radians), loc[:, 0]) + np.outer(np.sin(radians), loc[:, 1]))

    m = gp.Container()
    t = gp.Set(m, "t", records=angles, description="angles in degrees")
    active = gp.Set(m, "active", domain=t, description="angles outside the beam")
    n = gp.Set(m, "n", records=range(len(loc)), description="antennas")
    cos = gp.Parameter(m, "cos_phase", domain=[t, n], records=np.cos(phase))
    sin = gp.Parameter(m, "sin_phase", domain=[t, n], records=np.sin(phase))
    re_w, im_w = gp.Variable(m, "re_w", domain=n), gp.Variable(m, "im_w", domain=n)
    re, im = gp.Variable(m, "re", domain=t), gp.Variable(m, "im", domain=t)
    re.fx["1"] = 1
    im.fx["1"] = 0
    level = gp.Variable(m, "level", type="positive", description="largest side lobe")

    needed = active[t] | gp.math.same_as(t, "1")
    real, imaginary = gp.Equation(m, "real", domain=t), gp.Equation(m, "imaginary", domain=t)
    real[t].where[needed] = re[t] == gp.Sum(n, cos[t, n] * re_w[n] - sin[t, n] * im_w[n])
    imaginary[t].where[needed] = im[t] == gp.Sum(n, sin[t, n] * re_w[n] + cos[t, n] * im_w[n])
    side_lobe = gp.Equation(m, "side_lobe", domain=t)
    side_lobe[active[t]] = gp.math.sqr(re[t]) + gp.math.sqr(im[t]) <= gp.math.sqr(level)

    equations = [real, imaginary, side_lobe]
    lowest = gp.Model(m, "lowest", equations=equations, problem="QCP", sense="min", objective=1 * level)
    energy = gp.Sum(n, gp.math.sqr(re_w[n]) + gp.math.sqr(im_w[n]))
    smallest = gp.Model(m, "smallest", equations=equations, problem="QCP", sense="min", objective=energy)

    def run(model, half_beam):
        active[t] = (gp.Ord(t) >= half_beam) & (gp.Ord(t) <= 360 - half_beam)
        model.solve(solver="IPOPT")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        return model.objective_value

    low, high = 1, START
    while high - low > 1:
        trial = -(-(high + low) // 2)
        if run(lowest, trial) <= LIMIT:
            high = trial
        else:
            low = trial
    level.fx[...] = LIMIT
    return {"halfbeam": high, "objective": run(smallest, high) ** 0.5}


if __name__ == "__main__":
    print(solve())
