"""Construction heuristics for the CVRP.

All heuristics work on internal node indices (file order, see
``Instance.index_of``) and return a :class:`solver.solution.Solution` whose
routes contain original customer IDs. Each returned solution is feasible by
construction (every customer exactly once, every route within capacity),
provided no single customer's demand exceeds capacity.

Implemented:
  * clarke_wright(lam)  - parallel savings, s(i,j) = d0i + d0j - lam * dij
  * sweep()             - polar-angle sweep, several starting angles
  * nearest_neighbour() - capacity-aware nearest unvisited customer
  * construct_best()    - runs all of the above and keeps the cheapest
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from solver.solution import Solution

DEFAULT_CW_LAMBDAS = (0.6, 0.8, 1.0, 1.2, 1.4)


@dataclass
class ConstructionResult:
    method: str
    solution: Solution
    elapsed_s: float


def _check_demands(instance) -> None:
    dep = instance.depot_index
    over = [instance.node_ids[k] for k in range(instance.n_nodes)
            if k != dep and instance.demands[k] > instance.capacity]
    if over:
        raise ValueError(f"Customers {over[:10]} have demand above capacity; "
                         "no feasible solution exists.")


def _to_solution(instance, dist, routes_idx) -> Solution:
    ids = instance.node_ids
    return Solution(instance, dist, [[ids[k] for k in r] for r in routes_idx if r])


# ----------------------------------------------------------------------------
# 1. Clarke-Wright parallel savings
# ----------------------------------------------------------------------------
def clarke_wright(instance, dist: np.ndarray, lam: float = 1.0) -> Solution:
    """Parallel Clarke-Wright savings with route-shape parameter ``lam``.

    Savings s(i,j) = d(0,i) + d(0,j) - lam * d(i,j) are processed in
    descending order (stable sort, so ties keep index order -> deterministic).
    Only pairs with s > 0 are considered. Routes are merged when i and j are
    endpoints of two different routes and the combined load fits; routes are
    reversed as needed so that any endpoint can join.
    """
    _check_demands(instance)
    dep = instance.depot_index
    cap = int(instance.capacity)
    dem = instance.demands
    cust = np.array([k for k in range(instance.n_nodes) if k != dep], dtype=np.int64)

    # Pairwise savings among customers (upper triangle only).
    d0 = dist[dep, cust].astype(np.float64)
    sub = dist[np.ix_(cust, cust)].astype(np.float64)
    sav = d0[:, None] + d0[None, :] - lam * sub
    iu, ju = np.triu_indices(len(cust), k=1)
    s = sav[iu, ju]
    keep = s > 0
    iu, ju, s = iu[keep], ju[keep], s[keep]
    order = np.argsort(-s, kind="stable")
    pairs_i = cust[iu[order]].tolist()
    pairs_j = cust[ju[order]].tolist()

    # Each customer starts in its own route.
    route_of = {int(k): int(k) for k in cust}        # node -> route key
    routes = {int(k): [int(k)] for k in cust}        # route key -> node list
    loads = {int(k): int(dem[k]) for k in cust}

    for i, j in zip(pairs_i, pairs_j):
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        if loads[ri] + loads[rj] > cap:
            continue
        a, b = routes[ri], routes[rj]
        # i and j must each be an endpoint of their route.
        if i != a[0] and i != a[-1]:
            continue
        if j != b[0] and j != b[-1]:
            continue
        # Orient so that a ends with i and b starts with j, then join a + b.
        if a[-1] != i:
            a.reverse()
        if b[0] != j:
            b.reverse()
        a.extend(b)
        loads[ri] += loads[rj]
        for k in b:
            route_of[k] = ri
        del routes[rj], loads[rj]

    return _to_solution(instance, dist, list(routes.values()))


# ----------------------------------------------------------------------------
# 2. Sweep
# ----------------------------------------------------------------------------
def sweep(instance, dist: np.ndarray, n_starts: int | None = None) -> Solution:
    """Polar sweep around the depot.

    Customers are sorted by polar angle around the depot; routes are filled in
    that order until the next customer would exceed capacity. The sweep is
    tried from several starting angles (by default every customer position, in
    both angular directions) and the cheapest result is kept. Within a route,
    customers are visited in sweep (angle) order.
    """
    _check_demands(instance)
    dep = instance.depot_index
    cap = int(instance.capacity)
    dem = instance.demands
    cust = np.array([k for k in range(instance.n_nodes) if k != dep], dtype=np.int64)
    dx = instance.coords[cust, 0] - instance.coords[dep, 0]
    dy = instance.coords[cust, 1] - instance.coords[dep, 1]
    ang = np.arctan2(dy, dx)
    base = cust[np.lexsort((np.hypot(dx, dy), ang))].tolist()   # angle, then radius
    n = len(base)
    starts = range(n) if n_starts is None else \
        sorted(set(np.linspace(0, n, num=min(n_starts, n), endpoint=False).astype(int).tolist()))

    d = dist
    best_cost, best_routes = None, None
    for direction in (1, -1):
        seq_all = base if direction == 1 else base[::-1]
        for st in starts:
            seq = seq_all[st:] + seq_all[:st]
            routes, cur, load, cost, prev = [], [], 0, 0, dep
            for k in seq:
                q = int(dem[k])
                if load + q > cap:
                    cost += int(d[prev, dep])
                    routes.append(cur)
                    cur, load, prev = [], 0, dep
                cost += int(d[prev, k])
                cur.append(k)
                load += q
                prev = k
                if best_cost is not None and cost >= best_cost:
                    break
            else:
                cost += int(d[prev, dep])
                routes.append(cur)
                if best_cost is None or cost < best_cost:
                    best_cost, best_routes = cost, routes
    return _to_solution(instance, dist, best_routes)


# ----------------------------------------------------------------------------
# 3. Nearest neighbour
# ----------------------------------------------------------------------------
def nearest_neighbour(instance, dist: np.ndarray) -> Solution:
    """From the depot, repeatedly go to the closest unvisited customer whose
    demand still fits; return to the depot when nothing fits and open a new
    route. Ties are broken by lowest internal index (deterministic)."""
    _check_demands(instance)
    dep = instance.depot_index
    cap = int(instance.capacity)
    dem = instance.demands
    n = instance.n_nodes
    unvisited = np.ones(n, dtype=bool)
    unvisited[dep] = False
    routes = []
    big = np.iinfo(np.int64).max
    while unvisited.any():
        cur, load, prev = [], 0, dep
        while True:
            fits = unvisited & (dem <= cap - load)
            if not fits.any():
                break
            cand = np.where(fits, dist[prev], big)
            k = int(np.argmin(cand))
            cur.append(k)
            load += int(dem[k])
            unvisited[k] = False
            prev = k
        routes.append(cur)
    return _to_solution(instance, dist, routes)


# ----------------------------------------------------------------------------
# Best-of
# ----------------------------------------------------------------------------
def construct_best(instance, dist: np.ndarray,
                   lambdas=DEFAULT_CW_LAMBDAS,
                   deadline: float | None = None):
    """Run CW for each lambda, sweep and nearest neighbour; keep the cheapest.

    Every call is timed with ``time.perf_counter`` (monotonic). If ``deadline``
    (a ``time.perf_counter()`` value) is given, remaining methods are skipped
    once it has passed; at least one method always runs.

    Returns ``(best_solution, results)`` where ``results`` is a list of
    :class:`ConstructionResult` in run order.
    """
    jobs = [(f"CW lambda={lam:g}", (lambda lam=lam: clarke_wright(instance, dist, lam)))
            for lam in lambdas]
    jobs += [("Sweep", lambda: sweep(instance, dist)),
             ("Nearest neighbour", lambda: nearest_neighbour(instance, dist))]
    results: list[ConstructionResult] = []
    for name, fn in jobs:
        if deadline is not None and results and time.perf_counter() >= deadline:
            break
        t0 = time.perf_counter()
        sol = fn()
        results.append(ConstructionResult(name, sol, time.perf_counter() - t0))
    best = min(results, key=lambda r: (r.solution.total_cost, r.solution.n_vehicles))
    return best.solution, results
