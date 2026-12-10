"""Reusable CVRP solution representation.

A solution is a list of routes. Each route is a list of *original customer
IDs*; the depot is implied at both ends and never stored. Per-route load and
per-route cost are cached and refreshed whenever a route is set through
:meth:`Solution.set_route` (or after calling :meth:`Solution.refresh`).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


class Solution:
    __slots__ = ("instance", "dist", "routes", "loads", "costs")

    def __init__(self, instance, dist: np.ndarray, routes: Iterable[Sequence[int]] = ()):
        self.instance = instance
        self.dist = dist
        self.routes: list[list[int]] = []
        self.loads: list[int] = []
        self.costs: list[int] = []
        for r in routes:
            self.append_route(r)

    # ---- per-route evaluation (uses the solver's distance matrix) ----
    def _route_load(self, route: Sequence[int]) -> int:
        idx = self.instance.index_of
        dem = self.instance.demands
        return int(sum(int(dem[idx[c]]) for c in route))

    def _route_cost(self, route: Sequence[int]) -> int:
        if not route:
            return 0
        idx = self.instance.index_of
        d = self.dist
        dep = self.instance.depot_index
        prev = dep
        total = 0
        for c in route:
            k = idx[c]
            total += int(d[prev, k])
            prev = k
        return total + int(d[prev, dep])

    # ---- mutation ----
    def append_route(self, route: Sequence[int]) -> None:
        r = list(route)
        self.routes.append(r)
        self.loads.append(self._route_load(r))
        self.costs.append(self._route_cost(r))

    def set_route(self, i: int, route: Sequence[int]) -> None:
        r = list(route)
        self.routes[i] = r
        self.loads[i] = self._route_load(r)
        self.costs[i] = self._route_cost(r)

    def remove_empty_routes(self) -> None:
        keep = [k for k, r in enumerate(self.routes) if r]
        self.routes = [self.routes[k] for k in keep]
        self.loads = [self.loads[k] for k in keep]
        self.costs = [self.costs[k] for k in keep]

    def refresh(self) -> None:
        """Recompute every cached load/cost (after editing routes directly)."""
        self.loads = [self._route_load(r) for r in self.routes]
        self.costs = [self._route_cost(r) for r in self.routes]

    def copy(self) -> "Solution":
        s = Solution.__new__(Solution)
        s.instance, s.dist = self.instance, self.dist
        s.routes = [list(r) for r in self.routes]
        s.loads, s.costs = list(self.loads), list(self.costs)
        return s

    # ---- summaries ----
    @property
    def total_cost(self) -> int:
        return int(sum(self.costs))

    @property
    def n_vehicles(self) -> int:
        return sum(1 for r in self.routes if r)

    def full_routes(self) -> list[list[int]]:
        """Routes with the depot made explicit at both ends (nonempty only)."""
        dep = self.instance.depot_id
        return [[dep, *r, dep] for r in self.routes if r]

    def route_table(self) -> list[dict]:
        cap = self.instance.capacity
        dep = self.instance.depot_id
        rows = []
        for v, (r, load, cost) in enumerate(
                ((r, l, c) for r, l, c in zip(self.routes, self.loads, self.costs) if r), start=1):
            rows.append({
                "vehicle": v,
                "stops": len(r),
                "sequence": [dep, *r, dep],
                "load": load,
                "capacity": cap,
                "utilization": load / cap,
                "distance": cost,
            })
        return rows

    def __repr__(self) -> str:
        return f"Solution(vehicles={self.n_vehicles}, total_cost={self.total_cost})"
