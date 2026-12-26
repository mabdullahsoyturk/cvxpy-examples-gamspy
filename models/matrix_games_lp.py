"""Both sides of a matrix game as linear programs (matrix_games_LP.py)."""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "matrix_games.npz")


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(12), description="moves of player 1")
    j = gp.Set(m, "j", records=range(12), description="moves of player 2")
    payoff = gp.Parameter(m, "payoff", domain=[i, j], records=DATA["P"], description="payment from 1 to 2")
    x = gp.Variable(m, "x", type="positive", domain=i)
    y = gp.Variable(m, "y", type="positive", domain=j)
    loss, gain = gp.Variable(m, "loss"), gp.Variable(m, "gain")
    mix_x, mix_y = gp.Equation(m, "mix_x"), gp.Equation(m, "mix_y")
    mix_x[...] = gp.Sum(i, x[i]) == 1
    mix_y[...] = gp.Sum(j, y[j]) == 1
    worst = gp.Equation(m, "worst", domain=j)
    worst[j] = gp.Sum(i, payoff[i, j] * x[i]) <= loss
    best = gp.Equation(m, "best", domain=i)
    best[i] = gp.Sum(j, payoff[i, j] * y[j]) >= gain
    first = gp.Model(m, "player_1", equations=[mix_x, worst], problem="LP", sense="min", objective=loss)
    second = gp.Model(m, "player_2", equations=[mix_y, best], problem="LP", sense="max", objective=gain)
    for model in (first, second):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
    return {"player_1": first.objective_value, "player_2": second.objective_value, "x": x.toDict(), "y": y.toDict()}


if __name__ == "__main__":
    print(solve())
