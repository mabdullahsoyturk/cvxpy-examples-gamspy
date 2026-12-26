"""Sudoku with the digits 0 to 8 (extensions/sudoku.py and sudoku_admm.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[2] / "data" / "sudoku.npz")


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=range(9), description="rows")
    c = gp.Set(m, "c", records=range(9), description="columns")
    v = gp.Set(m, "v", records=range(9), description="digits")
    b = gp.Set(m, "b", records=range(9), description="blocks")
    block = gp.Set(
        m, "block", domain=[b, r, c], records=[(3 * (i // 3) + j // 3, i, j) for i in range(9) for j in range(9)]
    )
    clue = gp.Set(m, "clue", domain=[r, c, v], records=DATA["clues"].tolist())
    x = gp.Variable(m, "x", type="binary", domain=[r, c, v], description="1 if the cell holds the digit")
    x.fx[clue[r, c, v]] = 1
    cell, row = gp.Equation(m, "cell", domain=[r, c]), gp.Equation(m, "row", domain=[r, v])
    column, square = gp.Equation(m, "column", domain=[c, v]), gp.Equation(m, "square", domain=[b, v])
    cell[r, c] = gp.Sum(v, x[r, c, v]) == 1
    row[r, v] = gp.Sum(c, x[r, c, v]) == 1
    column[c, v] = gp.Sum(r, x[r, c, v]) == 1
    square[b, v] = gp.Sum(block[b, r, c], x[r, c, v]) == 1
    model = gp.Model(m, "sudoku", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"grid": x.toDense().argmax(axis=2).tolist()}


if __name__ == "__main__":
    print(solve())
