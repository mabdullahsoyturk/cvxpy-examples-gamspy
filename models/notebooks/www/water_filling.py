"""Water-filling, example 5.2 (notebooks/WWW/water_filling_BVex5.2.ipynb)."""

import gamspy as gp

ALPHA = [0.8, 1.0, 1.2]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3), description="channels")
    alpha = gp.Parameter(m, "alpha", domain=i, records=list(enumerate(ALPHA)))
    x = gp.Variable(m, "x", type="positive", domain=i, description="power")
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, x[i]) == 1
    capacity = gp.Sum(i, gp.math.log(alpha[i] + x[i]))
    model = gp.Model(m, "water_filling", equations=[total], problem="NLP", sense="max", objective=capacity)
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # concave maximization
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
