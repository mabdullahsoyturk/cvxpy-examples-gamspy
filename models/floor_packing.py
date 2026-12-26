"""Minimum perimeter floor plan for five boxes with given relative positions (floor_packing.py).

The geometric mean constraint on the area becomes width * height >= minimum area, a convex set for positive sizes.
"""

import gamspy as gp

AREA = {"1": 180, "2": 80, "3": 80, "4": 80, "5": 80}
LEFT_OF = [("1", "3"), ("3", "5"), ("2", "3"), ("4", "5")]
BELOW = [("2", "1"), ("1", "4"), ("3", "4")]
MARGIN = 1
ASPECT = 5


def solve():
    m = gp.Container()
    b = gp.Set(m, "b", records=list(AREA), description="boxes")
    c = gp.Alias(m, "c", b)
    left_of = gp.Set(m, "left_of", domain=[b, c], records=LEFT_OF)
    below = gp.Set(m, "below", domain=[b, c], records=BELOW)
    area = gp.Parameter(m, "area", domain=b, records=list(AREA.items()))
    x, y = gp.Variable(m, "x", domain=b), gp.Variable(m, "y", domain=b)
    x.lo[b] = MARGIN
    y.lo[b] = MARGIN
    w, h = gp.Variable(m, "w", type="positive", domain=b), gp.Variable(m, "h", type="positive", domain=b)
    w.l[b] = gp.math.sqrt(area[b])
    h.l[b] = gp.math.sqrt(area[b])
    width, height = gp.Variable(m, "width"), gp.Variable(m, "height")

    size = gp.Equation(m, "size", domain=b)
    size[b] = w[b] * h[b] >= area[b]
    flat, tall = gp.Equation(m, "flat", domain=b), gp.Equation(m, "tall", domain=b)
    flat[b] = w[b] <= ASPECT * h[b]
    tall[b] = h[b] <= ASPECT * w[b]
    fit_x, fit_y = gp.Equation(m, "fit_x", domain=b), gp.Equation(m, "fit_y", domain=b)
    fit_x[b] = x[b] + w[b] + MARGIN <= width
    fit_y[b] = y[b] + h[b] + MARGIN <= height
    order_x, order_y = gp.Equation(m, "order_x", domain=[b, c]), gp.Equation(m, "order_y", domain=[b, c])
    order_x[left_of[b, c]] = x[b] + w[b] + MARGIN <= x[c]
    order_y[below[b, c]] = y[b] + h[b] + MARGIN <= y[c]
    model = gp.Model(m, "floor", equations=m.getEquations(), problem="QCP", sense="min", objective=2 * (width + height))
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex feasible set
    return {"objective": model.objective_value, "width": width.toValue(), "height": height.toValue()}


if __name__ == "__main__":
    print(solve())
