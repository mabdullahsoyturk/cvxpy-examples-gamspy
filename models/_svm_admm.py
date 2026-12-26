"""Consensus ADMM for a support vector machine whose samples are split over several workers."""

import gamspy as gp
import numpy as np


def consensus(sample, label, splits, gamma, rounds, rho=1.0):
    """Minimize the sum over the splits of norm(w) + gamma * hinge loss; w holds the weights and the offset.

    The local problems are independent, so each round solves them as one second-order cone program.
    """
    rows = np.column_stack([sample * label[:, None], -label])
    m = gp.Container()
    s = gp.Set(m, "s", records=range(splits), description="workers")
    i = gp.Set(m, "i", records=range(len(label)), description="samples")
    j = gp.Set(m, "j", records=range(rows.shape[1]), description="weights, the last one is the offset")
    owner = gp.Set(m, "owner", domain=[i, s], records=[(k, k * splits // len(label)) for k in range(len(label))])
    a = gp.Parameter(m, "a", domain=[i, j], records=rows)
    centre = gp.Parameter(m, "centre", domain=[s, j], description="point of the proximal step")

    w = gp.Variable(m, "w", domain=[s, j])
    length = gp.Variable(m, "length", type="positive", domain=s, description="norm of w")
    slack = gp.Variable(m, "slack", type="positive", domain=i)
    hinge = gp.Equation(m, "hinge", domain=[i, s])
    hinge[owner[i, s]] = slack[i] >= 1 - gp.Sum(j, a[i, j] * w[s, j])
    cone = gp.Equation(m, "cone", domain=s)
    cone[s] = gp.math.sqr(length[s]) >= gp.Sum(j, gp.math.sqr(w[s, j]))
    model = gp.Model(
        m,
        "local_step",
        equations=[hinge, cone],
        problem="QCP",
        sense="min",
        objective=gp.Sum(s, length[s])
        + gamma * gp.Sum(i, slack[i])
        + rho / 2 * gp.Sum([s, j], gp.math.sqr(w[s, j] - centre[s, j])),
    )
    average, dual = np.zeros(rows.shape[1]), np.zeros((splits, rows.shape[1]))
    for _ in range(rounds):
        centre.setRecords(average - dual)
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)  # convex
        points = w.toDense()
        average = points.mean(axis=0)
        dual = dual + points - average
    return {"w": average.tolist(), "misclassified": int(np.sum(rows @ average <= 0))}
