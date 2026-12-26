"""Positive semidefinite matrices as products of a lower triangular factor with its transpose."""

import gamspy as gp


def gram(m, name, i, j, k):
    """Return the expression (L L')[i, j] for a new lower triangular variable L; i, j and k are aliases."""
    factor = gp.Variable(m, name, domain=[i, k], description="lower triangular factor")
    factor.l[i, k].where[gp.Ord(i) == gp.Ord(k)] = 1
    factor.l[i, k].where[gp.Ord(i) > gp.Ord(k)] = 0.1
    return gp.Sum(k.where[(gp.Ord(k) <= gp.Ord(i)) & (gp.Ord(k) <= gp.Ord(j))], factor[i, k] * factor[j, k])
