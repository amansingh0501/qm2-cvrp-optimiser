"""Independent feasibility and objective validator for CVRP solutions.

Deliberately self-contained: it does NOT use the solver's distance matrix,
the Solution class caches, or any search code. It recomputes everything from
the raw instance data (node IDs, coordinates, demands, depot, capacity) using
plain Python ``math``.

Routes are given explicitly with the depot at both ends, e.g.
``[[depot, 5, 9, depot], [depot, 2, depot]]`` (``Solution.full_routes()``).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class ValidationReport:
    feasible: bool
    violations: list[str] = field(default_factory=list)
    total_distance: int | None = None      # recomputed from raw coordinates
    claimed_distance: int | None = None
    n_routes: int = 0
    route_loads: list[int] = field(default_factory=list)
    route_distances: list[int] = field(default_factory=list)


def _edge(a: tuple[float, float], b: tuple[float, float]) -> int:
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


def validate(instance, routes: Sequence[Sequence[int]],
             claimed_total: int | None = None,
             claimed_route_loads: Sequence[int] | None = None,
             claimed_route_distances: Sequence[int] | None = None) -> ValidationReport:
    """Check a set of explicit depot-to-depot routes against the raw instance.

    Checks: valid node IDs; each route starts and ends at the depot; depot not
    visited mid-route; every customer visited exactly once; route load within
    capacity; recomputed total distance equals ``claimed_total`` (if given);
    optional per-route claimed loads/distances also compared.
    """
    v: list[str] = []
    depot = int(instance.depot_id)
    capacity = int(instance.capacity)
    ids = [int(i) for i in instance.node_ids]
    coord = {nid: (float(instance.coords[k][0]), float(instance.coords[k][1]))
             for k, nid in enumerate(ids)}
    demand = {nid: int(instance.demands[k]) for k, nid in enumerate(ids)}
    customers = set(ids) - {depot}

    visits: Counter = Counter()
    loads: list[int] = []
    dists: list[int] = []
    total = 0
    distance_ok = True

    if not routes and customers:
        v.append("Solution has no routes.")

    for r_no, route in enumerate(routes, start=1):
        route = [int(x) for x in route]
        if len(route) < 2:
            v.append(f"Route {r_no}: has fewer than 2 nodes; must start and end at depot {depot}.")
            loads.append(0); dists.append(0)
            continue
        if route[0] != depot:
            v.append(f"Route {r_no}: starts at node {route[0]}, not depot {depot}.")
        if route[-1] != depot:
            v.append(f"Route {r_no}: ends at node {route[-1]}, not depot {depot}.")
        inner = route[1:-1]
        if not inner:
            v.append(f"Route {r_no}: empty route (no customers).")

        bad = [x for x in route if x not in coord]
        if bad:
            v.append(f"Route {r_no}: invalid node ID(s) {bad}.")
            distance_ok = False
        mid_depot = [p for p, x in enumerate(inner, start=1) if x == depot]
        if mid_depot:
            v.append(f"Route {r_no}: depot {depot} appears mid-route at position(s) {mid_depot}.")

        # Count every customer occurrence in the route (also at the endpoints,
        # so a route with a missing depot end still accounts for its customers).
        load = 0
        for x in route:
            if x in customers:
                visits[x] += 1
                load += demand[x]
        loads.append(load)
        if load > capacity:
            v.append(f"Route {r_no}: load {load} exceeds capacity {capacity} (by {load - capacity}).")

        if bad:
            dists.append(0)
        else:
            d = sum(_edge(coord[a], coord[b]) for a, b in zip(route, route[1:]))
            dists.append(d)
            total += d

    dup = sorted(c for c, n in visits.items() if n > 1)
    if dup:
        v.append(f"{len(dup)} customer(s) visited more than once: "
                 f"{', '.join(f'{c} (x{visits[c]})' for c in dup[:20])}"
                 f"{' ...' if len(dup) > 20 else ''}.")
    missing = sorted(customers - set(visits))
    if missing:
        v.append(f"{len(missing)} customer(s) not visited: {missing[:20]}"
                 f"{' ...' if len(missing) > 20 else ''}.")

    if claimed_total is not None:
        if not distance_ok:
            v.append("Total distance cannot be verified because of invalid node IDs.")
        elif int(claimed_total) != total:
            v.append(f"Claimed total distance {claimed_total} != recomputed {total}.")
    if claimed_route_loads is not None:
        for r_no, (c, a) in enumerate(zip(claimed_route_loads, loads), start=1):
            if int(c) != a:
                v.append(f"Route {r_no}: claimed load {c} != recomputed {a}.")
        if len(claimed_route_loads) != len(loads):
            v.append(f"Claimed {len(claimed_route_loads)} route loads for {len(loads)} routes.")
    if claimed_route_distances is not None:
        for r_no, (c, a) in enumerate(zip(claimed_route_distances, dists), start=1):
            if int(c) != a:
                v.append(f"Route {r_no}: claimed distance {c} != recomputed {a}.")
        if len(claimed_route_distances) != len(dists):
            v.append(f"Claimed {len(claimed_route_distances)} route distances for {len(dists)} routes.")

    return ValidationReport(
        feasible=not v,
        violations=v,
        total_distance=total if distance_ok else None,
        claimed_distance=claimed_total,
        n_routes=len(routes),
        route_loads=loads,
        route_distances=dists,
    )


def validate_solution(solution) -> ValidationReport:
    """Validate a :class:`solver.solution.Solution`, including its cached values."""
    nonempty = [k for k, r in enumerate(solution.routes) if r]
    return validate(
        solution.instance,
        solution.full_routes(),
        claimed_total=solution.total_cost,
        claimed_route_loads=[solution.loads[k] for k in nonempty],
        claimed_route_distances=[solution.costs[k] for k in nonempty],
    )
