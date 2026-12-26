"""Largest circle inside a polygon, the Chebyshev center (chebyshev.py)."""

import gamspy as gp

NORMALS = [[2, 1], [2, -1], [-1, 2], [-1, -2]]


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=range(4), description="half planes")
    d = gp.Set(m, "d", records=["x", "y"])
    a = gp.Parameter(
        m, "a", domain=[k, d], records=[(i, c, v) for i, row in enumerate(NORMALS) for c, v in zip("xy", row)]
    )
    center = gp.Variable(m, "center", domain=d)
    radius = gp.Variable(m, "radius")
    inside = gp.Equation(m, "inside", domain=k)
    inside[k] = gp.Sum(d, a[k, d] * center[d]) + gp.math.sqrt(gp.Sum(d, gp.math.sqr(a[k, d]))) * radius <= 1
    model = gp.Model(m, "chebyshev", equations=[inside], problem="LP", sense="max", objective=radius)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "center": center.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
