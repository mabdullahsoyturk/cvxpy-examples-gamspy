"""Voltages and currents of a small circuit as a feasibility problem (advanced/circuits.py).

The upstream classes for nodes and devices become sets with their data in parameters.
"""

import gamspy as gp

RESISTORS = {"r1": ("n0", "n1", 0.25), "r2": ("n0", "n1", 1), "r3": ("n1", "n2", 4), "r4": ("n1", "n2", 1)}
SOURCES = {"battery": ("n0", "n2", 10)}


def solve():
    devices = RESISTORS | SOURCES
    m = gp.Container()
    n = gp.Set(m, "n", records=["n0", "n1", "n2"], description="nodes, n0 is the ground")
    d = gp.Set(m, "d", records=list(devices), description="devices")
    ends = [(k, plus, 1) for k, (plus, _, _) in devices.items()] + [
        (k, minus, -1) for k, (_, minus, _) in devices.items()
    ]
    end = gp.Parameter(
        m, "end", domain=[d, n], records=ends, description="1 at the positive and -1 at the negative end"
    )
    resistance = gp.Parameter(m, "resistance", domain=d, records=[(k, v[2]) for k, v in RESISTORS.items()])
    supply = gp.Parameter(m, "supply", domain=d, records=[(k, v[2]) for k, v in SOURCES.items()])

    voltage = gp.Variable(m, "voltage", domain=n)
    voltage.fx["n0"] = 0
    current = gp.Variable(m, "current", domain=d)
    drop = gp.Equation(m, "drop", domain=d, description="voltage difference over a device")
    drop[d] = gp.Sum(n, end[d, n] * voltage[n]) == supply[d] - resistance[d] * current[d]
    balance = gp.Equation(m, "balance", domain=n, description="currents add up to zero at a node")
    balance[n] = gp.Sum(d, end[d, n] * current[d]) == 0
    model = gp.Model(m, "circuit", equations=[drop, balance], problem="LP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"voltages": voltage.toDense().tolist(), "currents": current.toDict()}


if __name__ == "__main__":
    print(solve())
