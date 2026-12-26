"""Discrete tomography: another binary image with the same line sums (advanced/cheshire_tomography.py).

The number of filled pixels is known for every row, column and diagonal. The model looks for an image with these sums
that shares as few pixels as possible with the original. A simple geometric pattern replaces the upstream picture.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "discrete_tomography.npz")


def solve():
    image = DATA["image"]
    size = len(image)
    m = gp.Container()
    r = gp.Set(m, "r", records=range(size), description="rows")
    c = gp.Set(m, "c", records=range(size), description="columns")
    d = gp.Set(m, "d", records=range(2 * size - 1), description="diagonals")
    original = gp.Parameter(m, "original", domain=[r, c], records=image)
    falling = gp.Set(m, "falling", domain=[d, r, c])
    falling[d, r, c] = gp.Ord(d) - 1 == gp.Ord(r) + gp.Ord(c) - 2
    rising = gp.Set(m, "rising", domain=[d, r, c])
    rising[d, r, c] = gp.Ord(d) == gp.Ord(r) - gp.Ord(c) + size
    x = gp.Variable(m, "x", type="binary", domain=[r, c])
    rows, columns = gp.Equation(m, "rows", domain=r), gp.Equation(m, "columns", domain=c)
    rows[r] = gp.Sum(c, x[r, c] - original[r, c]) == 0
    columns[c] = gp.Sum(r, x[r, c] - original[r, c]) == 0
    diagonal, antidiagonal = gp.Equation(m, "diagonal", domain=d), gp.Equation(m, "antidiagonal", domain=d)
    diagonal[d] = gp.Sum(falling[d, r, c], x[r, c] - original[r, c]) == 0
    antidiagonal[d] = gp.Sum(rising[d, r, c], x[r, c] - original[r, c]) == 0
    overlap = gp.Sum([r, c], original[r, c] * x[r, c])
    model = gp.Model(m, "tomography", equations=m.getEquations(), problem="MIP", sense="min", objective=overlap)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "image": x.toDense().round().astype(int).tolist()}


if __name__ == "__main__":
    print(solve())
