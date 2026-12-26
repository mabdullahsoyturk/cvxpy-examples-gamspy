"""Parking maneuver of a car with bounded controls (nlp_examples/control_of_car.py).

The problem is nonconvex; the solution is local.
"""

import gamspy as gp
import numpy as np

STEPS = 50
H = 0.1
WHEELBASE = 0.1
GAMMA = 10
TARGET = {"east": 0.5, "north": 0.5, "angle": -np.pi / 2}


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(STEPS + 1), description="time steps")
    s = gp.Set(m, "s", records=list(TARGET), description="position and orientation")
    c = gp.Set(m, "c", records=["speed", "steering"], description="controls")
    x = gp.Variable(m, "x", domain=[t, s])
    x.fx["0", s] = 0
    for name, value in TARGET.items():
        x.fx[str(STEPS), name] = value
    u = gp.Variable(m, "u", domain=[t, c])
    u.lo[t, "speed"] = -0.15
    u.up[t, "speed"] = 0.6
    u.lo[t, "steering"] = -np.pi / 8
    u.up[t, "steering"] = np.pi / 8
    rate = gp.Parameter(m, "rate", domain=c, records=[("speed", 0.35), ("steering", np.pi / 10)])
    now = gp.Ord(t) <= STEPS
    later = now & (gp.Ord(t) > 1)

    east, north = gp.Equation(m, "east", domain=t), gp.Equation(m, "north", domain=t)
    turn = gp.Equation(m, "turn", domain=t)
    speed, heading = u[t, "speed"], x[t, "angle"]
    east[t].where[now] = x[t.lead(1), "east"] == x[t, "east"] + H * speed * gp.math.cos(heading)
    north[t].where[now] = x[t.lead(1), "north"] == x[t, "north"] + H * speed * gp.math.sin(heading)
    turn[t].where[now] = x[t.lead(1), "angle"] == heading + H * speed / WHEELBASE * gp.math.tan(u[t, "steering"])
    faster, slower = gp.Equation(m, "faster", domain=[t, c]), gp.Equation(m, "slower", domain=[t, c])
    faster[t, c].where[later] = u[t, c] - u[t.lag(1), c] <= H * rate[c]
    slower[t, c].where[later] = u[t, c] - u[t.lag(1), c] >= -H * rate[c]

    effort = gp.Sum([t, c], gp.math.sqr(u[t, c]).where[now])
    change = gp.Sum([t, c], gp.math.sqr(u[t, c] - u[t.lag(1), c]).where[later])
    model = gp.Model(
        m, "parking", equations=m.getEquations(), problem="NLP", sense="min", objective=effort + GAMMA * change
    )
    # start from a simulated curve to the left and then to the right; most other starts end in infeasible points
    curve = np.array([[0.4, 0.25 if n < 0.3 * STEPS else -0.25] for n in range(STEPS + 1)])
    state = np.zeros((STEPS + 1, len(TARGET)))
    for n, (v, steering) in enumerate(curve[:-1]):
        angle = state[n, 2]
        state[n + 1] = state[n] + H * v * np.array([np.cos(angle), np.sin(angle), np.tan(steering) / WHEELBASE])
    start_u = gp.Parameter(m, "start_u", domain=[t, c], records=curve)
    start_x = gp.Parameter(m, "start_x", domain=[t, s], records=state)
    u.l[t, c] = start_u[t, c]
    x.l[t, s].where[later] = start_x[t, s]
    model.solve(solver="IPOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "path": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
