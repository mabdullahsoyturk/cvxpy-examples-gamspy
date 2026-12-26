"""Deconvolution of a nonnegative signal; the norm of the misfit, computed from its square."""

import gamspy as gp


def fit(kernel, noisy):
    m = gp.Container()
    size = len(noisy) - len(kernel) + 1
    t = gp.Set(m, "t", records=range(len(noisy)), description="samples of the observed signal")
    i = gp.Set(m, "i", records=range(size), description="samples of the original signal")
    response = gp.Parameter(
        m,
        "response",
        domain=[t, i],
        records=[(n + k, n, float(v)) for n in range(size) for k, v in enumerate(kernel)],
    )
    observed = gp.Parameter(m, "observed", domain=t, records=noisy)
    x = gp.Variable(m, "x", type="positive", domain=i)
    r = gp.Variable(m, "r", domain=t)
    residual = gp.Equation(m, "residual", domain=t)
    residual[t] = r[t] == gp.Sum(i, response[t, i] * x[i]) - observed[t]
    model = gp.Model(
        m, "deconvolution", equations=[residual], problem="QCP", sense="min", objective=gp.Sum(t, gp.math.sqr(r[t]))
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal  # convex QP
    return {"objective": model.objective_value**0.5}
