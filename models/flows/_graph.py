"""Random graph with 20 nodes shared by the flow models."""

from pathlib import Path

import gamspy as gp
import numpy as np

EDGES = np.load(Path(__file__).resolve().parents[2] / "data" / "flow_graph.npz")["edges"]
NODES = 20


def network(m):
    """Return nodes n, edges e, the incidence (+1 at the head, -1 at the tail) and the capacity."""
    n = gp.Set(m, "n", records=range(NODES), description="nodes")
    e = gp.Set(m, "e", records=range(len(EDGES)), description="edges")
    ends = [(int(tail), k, -1) for k, (tail, _, _) in enumerate(EDGES)]
    ends += [(int(head), k, 1) for k, (_, head, _) in enumerate(EDGES)]
    incidence = gp.Parameter(m, "incidence", domain=[n, e], records=ends)
    capacity = gp.Parameter(m, "capacity", domain=e, records=EDGES[:, 2])
    return n, e, incidence, capacity
