"""Chemical equilibrium of a hydrazine and oxygen mixture (nlp_examples/chemical_equilibrium.ipynb)."""

import gamspy as gp

ENERGY = {
    "H": -6.089,
    "H2": -17.164,
    "H2O": -34.054,
    "N": -5.914,
    "N2": -24.721,
    "NH": -14.986,
    "NO": -24.100,
    "O": -10.708,
    "O2": -26.662,
    "OH": -22.179,
}
ATOMS = {
    "H": {"H": 1, "H2": 2, "H2O": 2, "NH": 1, "OH": 1},
    "N": {"N": 1, "N2": 2, "NH": 1, "NO": 1},
    "O": {"H2O": 1, "NO": 1, "O": 1, "O2": 2, "OH": 1},
}
MIXTURE = {"H": 2, "N": 1, "O": 1}


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(ENERGY), description="compounds")
    e = gp.Set(m, "e", records=list(ATOMS), description="elements")
    energy = gp.Parameter(m, "energy", domain=c, records=list(ENERGY.items()))
    atoms = gp.Parameter(
        m, "atoms", domain=[e, c], records=[(i, j, v) for i, row in ATOMS.items() for j, v in row.items()]
    )
    mixture = gp.Parameter(m, "mixture", domain=e, records=list(MIXTURE.items()))
    x = gp.Variable(m, "x", type="positive", domain=c, description="moles")
    x.lo[c] = 1e-9
    x.l[c] = 0.1
    total = gp.Variable(m, "total", type="positive", description="moles in the mixture")
    total.lo[...] = 1e-3
    total.l[...] = 1
    balance = gp.Equation(m, "balance", domain=e)
    balance[e] = gp.Sum(c, atoms[e, c] * x[c]) == mixture[e]
    add_up = gp.Equation(m, "add_up")
    add_up[...] = total == gp.Sum(c, x[c])
    gibbs = gp.Sum(c, x[c] * (energy[c] + gp.math.log(x[c] / total)))
    model = gp.Model(m, "equilibrium", equations=[balance, add_up], problem="NLP", sense="min", objective=gibbs)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex
    return {"objective": model.objective_value, "total": total.toValue(), "moles": x.toDict()}


if __name__ == "__main__":
    print(solve())
