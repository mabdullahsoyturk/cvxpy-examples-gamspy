"""Least total power of transmitters with a limit on interference (notebooks/dgp/power_control.ipynb).

A linear program. Upstream multiplies every interference gain by the sum of all powers; that version is solved first,
the version with the power of each transmitter second.
"""

import gamspy as gp
import numpy as np

GAIN = np.array(
    [
        [1.0, 0.1, 0.2, 0.1, 0.05],
        [0.1, 1.0, 0.1, 0.1, 0.05],
        [0.2, 0.1, 1.0, 0.2, 0.2],
        [0.1, 0.1, 0.2, 1.0, 0.1],
        [0.05, 0.05, 0.2, 0.1, 1.0],
    ]
)
NOISE = 0.5
RATIO = 0.2


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="transmitters and receivers")
    k = gp.Alias(m, "k", i)
    gain = gp.Parameter(m, "gain", domain=[i, k], records=GAIN)
    p = gp.Variable(m, "p", type="positive", domain=i)
    p.lo[i] = 0.1
    p.up[i] = 5
    others = gp.Sum(k, gain[i, k].where[gp.Ord(i) != gp.Ord(k)])
    upstream, separate = gp.Equation(m, "upstream", domain=i), gp.Equation(m, "separate", domain=i)
    upstream[i] = RATIO * (NOISE + others * gp.Sum(k, p[k])) <= gain[i, i] * p[i]
    interference = gp.Sum(k, (gain[i, k] * p[k]).where[gp.Ord(i) != gp.Ord(k)])
    separate[i] = RATIO * (NOISE + interference) <= gain[i, i] * p[i]
    values, powers = [], []
    for name, equation in (("as_upstream", upstream), ("corrected", separate)):
        model = gp.Model(m, name, equations=[equation], problem="LP", sense="min", objective=gp.Sum(i, p[i]))
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        values.append(model.objective_value)
        powers.append(p.toDense().tolist())
    return {"objective": values[0], "p": powers[0], "objective_separate_powers": values[1]}


if __name__ == "__main__":
    print(solve())
