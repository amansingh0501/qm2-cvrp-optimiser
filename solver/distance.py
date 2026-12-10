"""Integer EUC_2D distance matrix.

Each edge is ``floor(sqrt((x_i-x_j)^2 + (y_i-y_j)^2) + 0.5)``, computed per edge
(never rounding only a total). Indices follow the instance's internal file
order (``Instance.node_ids``).
"""

from __future__ import annotations

import numpy as np


def euc2d_matrix(coords: np.ndarray) -> np.ndarray:
    """Full n x n int64 matrix of rounded Euclidean distances."""
    coords = np.asarray(coords, dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    exact = np.sqrt((diff ** 2).sum(axis=2))
    return np.floor(exact + 0.5).astype(np.int64)


def build_distance_matrix(instance) -> np.ndarray:
    """Distance matrix for a parsed :class:`solver.parser.Instance`."""
    if instance.edge_weight_type != "EUC_2D":
        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE {instance.edge_weight_type!r}")
    return euc2d_matrix(instance.coords)
