"""Local search operators for the CVRP.

Intra-route improvement (this module, so far):
  * 2-opt  - reverse a segment of a route
  * Or-opt - move a chain of 1, 2 or 3 consecutive customers elsewhere in the
             same route (both orientations of the chain are tried)

Every candidate move is evaluated by an O(1) delta (removed edges minus added
edges) on the symmetric integer distance matrix; full route costs are never
recomputed to test a move. Moves are applied first-improvement, and each route
is repeated until neither operator finds an improving move.

Routes are handled internally as lists of node *indices* with the depot at
both ends; the Solution stores original customer IDs.
"""

from __future__ import annotations

import time


# ----------------------------------------------------------------------------
# Single-route operators on an index list r = [depot, c1, ..., cm, depot]
# ----------------------------------------------------------------------------
def two_opt_move(r: list[int], D) -> int:
    """Apply the first improving 2-opt move on route r, if any.

    Move (i, j), 0 <= i < j-1, j <= len(r)-2: replace edges (r[i], r[i+1]) and
    (r[j], r[j+1]) by (r[i], r[j]) and (r[i+1], r[j+1]), i.e. reverse
    r[i+1..j]. Returns the cost change of the applied move (0 if none).
    """
    n = len(r)
    for i in range(n - 3):
        a, b = r[i], r[i + 1]
        Da, Db = D[a], D[b]
        dab = Da[b]
        for j in range(i + 2, n - 1):
            c, e = r[j], r[j + 1]
            delta = Da[c] + Db[e] - dab - D[c][e]
            if delta < 0:
                r[i + 1:j + 1] = r[i + 1:j + 1][::-1]
                return delta
    return 0


def two_opt_route(r: list[int], D) -> int:
    """Apply improving 2-opt moves until none is left. Returns total delta."""
    total = 0
    while True:
        d = two_opt_move(r, D)
        if d == 0:
            return total
        total += d


def or_opt_route(r: list[int], D, max_len: int = 3) -> int:
    """Apply one improving Or-opt move (first improvement), if any.

    A chain r[s..s+L-1] (L = 1..max_len) is removed and reinserted between two
    consecutive nodes (u, v) elsewhere in the same route, in either
    orientation. Returns the cost change of the applied move (0 if none).
    """
    n = len(r)
    m = n - 2                                   # number of customers
    for L in range(1, max_len + 1):
        if L >= m:                              # nothing to move it relative to
            break
        for s in range(1, m - L + 2):
            e = s + L - 1
            p, f, l, q = r[s - 1], r[s], r[e], r[e + 1]
            remove_gain = D[p][f] + D[l][q] - D[p][q]
            Df, Dl = D[f], D[l]
            for k in range(n - 1):
                if s - 1 <= k <= e:             # edges touching the chain / no-op
                    continue
                u, v = r[k], r[k + 1]
                duv = D[u][v]
                fwd = D[u][f] + Dl[v] - duv     # u -> f ... l -> v
                rev = D[u][l] + Df[v] - duv     # u -> l ... f -> v
                best = fwd if fwd <= rev else rev
                delta = best - remove_gain
                if delta < 0:
                    chain = r[s:e + 1]
                    if rev < fwd:
                        chain.reverse()
                    rest = r[:s] + r[e + 1:]
                    pos = k + 1 if k < s else k + 1 - L   # insert after u
                    r[:] = rest[:pos] + chain + rest[pos:]
                    return delta
    return 0


def improve_route(r: list[int], D, max_chain: int = 3) -> int:
    """2-opt and Or-opt on one route until neither improves. Returns delta."""
    total = 0
    while True:
        total += two_opt_route(r, D)
        d = or_opt_route(r, D, max_chain)
        if d == 0:
            return total
        total += d


# ----------------------------------------------------------------------------
# Solution-level driver
# ----------------------------------------------------------------------------
def intra_route_improve(solution, D=None, max_chain: int = 3,
                        deadline: float | None = None) -> dict:
    """Improve every route of ``solution`` in place with 2-opt + Or-opt.

    ``D`` may be a nested list copy of the distance matrix (faster scalar
    access); it is built from ``solution.dist`` if omitted. If ``deadline``
    (a ``time.perf_counter()`` value) is reached, remaining routes are left
    unchanged. Returns stats: predicted delta (sum of move deltas), routes
    improved, and whether the run completed.
    """
    if D is None:
        D = solution.dist.tolist()
    inst = solution.instance
    idx, ids, dep = inst.index_of, inst.node_ids, inst.depot_index
    predicted = 0
    improved_routes = 0
    completed = True
    for k, route in enumerate(solution.routes):
        if deadline is not None and time.perf_counter() >= deadline:
            completed = False
            break
        if len(route) < 3:          # 2-opt / Or-opt need at least 3 customers
            continue
        r = [dep] + [idx[c] for c in route] + [dep]
        d = improve_route(r, D, max_chain)
        if d < 0:
            solution.set_route(k, [ids[x] for x in r[1:-1]])
            predicted += d
            improved_routes += 1
    return {"predicted_delta": predicted, "routes_improved": improved_routes,
            "completed": completed}


# ============================================================================
# Full local search: intra-route + granular inter-route moves
# ============================================================================
MOVE_ORDER = ("2-opt", "or-opt", "relocate", "swap", "2-opt*")


def neighbour_lists(instance, dist, k: int = 20) -> list[list[int]]:
    """For each node index, its k nearest *customers* (by the distance matrix,
    ties by index). The depot's own list is empty; the depot never appears."""
    import numpy as np
    n = instance.n_nodes
    dep = instance.depot_index
    d = np.array(dist, dtype=np.float64, copy=True)
    d[:, dep] = np.inf
    np.fill_diagonal(d, np.inf)
    k = min(k, n - 2)
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    out = order.tolist()
    out[dep] = []
    return out


class LocalSearch:
    """Index-based working state for local search.

    routes[r]  : list of customer indices (depot implied at both ends)
    loads[r]   : cached route load
    pref[r][k] : cached load of routes[r][:k]  (len = len(route) + 1)
    route_of / pos_of : node index -> route number / position in route
    cost       : tracked total distance (updated only by move deltas)
    """

    def __init__(self, solution, K: int = 20, debug: bool = False, D=None, neigh=None):
        inst = solution.instance
        self.inst = inst
        self.dist = solution.dist
        self.D = D if D is not None else solution.dist.tolist()
        self.dem = [int(x) for x in inst.demands]
        self.cap = int(inst.capacity)
        self.dep = inst.depot_index
        self.neigh = neigh if neigh is not None else neighbour_lists(inst, solution.dist, K)
        idx = inst.index_of
        self.routes = [[idx[c] for c in r] for r in solution.routes if r]
        n = inst.n_nodes
        self.route_of = [-1] * n
        self.pos_of = [-1] * n
        self.loads, self.pref = [], []
        for r in range(len(self.routes)):
            self.loads.append(0)
            self.pref.append([0])
            self._reindex(r)
        self.cost = solution.total_cost
        self.debug = debug
        self.counts = {m: 0 for m in MOVE_ORDER}
        self.debug_checks = 0
        self._ptr = {m: 0 for m in MOVE_ORDER[2:]}
        self._touched = ()

    # ---- bookkeeping ----
    def _reindex(self, r: int) -> None:
        route, dem = self.routes[r], self.dem
        pref = [0]
        s = 0
        for p, c in enumerate(route):
            self.route_of[c] = r
            self.pos_of[c] = p
            s += dem[c]
            pref.append(s)
        self.pref[r] = pref
        self.loads[r] = s

    def _pred(self, c: int) -> int:
        p = self.pos_of[c]
        return self.routes[self.route_of[c]][p - 1] if p > 0 else self.dep

    def _succ(self, c: int) -> int:
        route = self.routes[self.route_of[c]]
        p = self.pos_of[c] + 1
        return route[p] if p < len(route) else self.dep

    # ---- intra-route operators on one route ----
    def _intra(self, r: int, op) -> int:
        route = self.routes[r]
        if len(route) < 3:
            return 0
        full = [self.dep] + route + [self.dep]
        d = op(full, self.D)
        if d < 0:
            self.routes[r] = full[1:-1]
            self._reindex(r)
        return d

    # ---- inter-route operators (granular, first improvement) ----
    def _try_relocate(self, u: int) -> int:
        D, dem, cap = self.D, self.dem, self.cap
        ra = self.route_of[u]
        pu, su = self._pred(u), self._succ(u)
        Du = D[u]
        gain = D[pu][u] + Du[su] - D[pu][su]           # saved by removing u
        du = dem[u]
        for v in self.neigh[u]:
            rb = self.route_of[v]
            if rb == ra or self.loads[rb] + du > cap:   # capacity check first
                continue
            pv, sv = self._pred(v), self._succ(v)
            # insert between pv and v  (u before v)
            d1 = D[pv][u] + Du[v] - D[pv][v] - gain
            # insert between v and sv  (u after v)
            d2 = D[v][u] + Du[sv] - D[v][sv] - gain
            if d1 < 0 or d2 < 0:
                pos = self.pos_of[v] if d1 <= d2 else self.pos_of[v] + 1
                self.routes[ra].pop(self.pos_of[u])
                self.routes[rb].insert(pos, u)
                self._reindex(ra)
                self._reindex(rb)
                self._touched = (ra, rb)
                return min(d1, d2)
        return 0

    def _try_swap(self, u: int) -> int:
        D, dem, cap = self.D, self.dem, self.cap
        ra = self.route_of[u]
        pu, su = self._pred(u), self._succ(u)
        du = dem[u]
        base_a = D[pu][u] + D[u][su]
        for v in self.neigh[u]:
            rb = self.route_of[v]
            if rb == ra:
                continue
            # swap u with a route-B neighbour w of v so that u ends next to v
            for w in (self._pred(v), self._succ(v)):
                if w == self.dep:
                    continue
                dw = dem[w]
                if (self.loads[ra] - du + dw > cap or
                        self.loads[rb] - dw + du > cap):     # both loads first
                    continue
                pw, sw = self._pred(w), self._succ(w)
                delta = (D[pu][w] + D[w][su] - base_a +
                         D[pw][u] + D[u][sw] - D[pw][w] - D[w][sw])
                if delta < 0:
                    pa, pb = self.pos_of[u], self.pos_of[w]
                    self.routes[ra][pa] = w
                    self.routes[rb][pb] = u
                    self._reindex(ra)
                    self._reindex(rb)
                    self._touched = (ra, rb)
                    return delta
        return 0

    def _try_two_opt_star(self, u: int) -> int:
        D, cap = self.D, self.cap
        ra = self.route_of[u]
        A = self.routes[ra]
        pa = self.pos_of[u]
        pu, su = self._pred(u), self._succ(u)
        prefA, loadA = self.pref[ra], self.loads[ra]
        for v in self.neigh[u]:
            rb = self.route_of[v]
            if rb == ra:
                continue
            B = self.routes[rb]
            pb = self.pos_of[v]
            prefB, loadB = self.pref[rb], self.loads[rb]
            pv, sv = self._pred(v), self._succ(v)
            # (1) new edge u -> v: A' = A[:pa+1] + B[pb:],  B' = B[:pb] + A[pa+1:]
            la = prefA[pa + 1] + loadB - prefB[pb]
            lb = prefB[pb] + loadA - prefA[pa + 1]
            if la <= cap and lb <= cap:
                delta = D[u][v] + D[pv][su] - D[u][su] - D[pv][v]
                if delta < 0:
                    self.routes[ra] = A[:pa + 1] + B[pb:]
                    self.routes[rb] = B[:pb] + A[pa + 1:]
                    self._reindex(ra)
                    self._reindex(rb)
                    self._touched = (ra, rb)
                    return delta
            # (2) new edge v -> u: A' = A[:pa] + B[pb+1:],  B' = B[:pb+1] + A[pa:]
            la = prefA[pa] + loadB - prefB[pb + 1]
            lb = prefB[pb + 1] + loadA - prefA[pa]
            if la <= cap and lb <= cap:
                delta = D[v][u] + D[pu][sv] - D[pu][u] - D[v][sv]
                if delta < 0:
                    self.routes[ra] = A[:pa] + B[pb + 1:]
                    self.routes[rb] = B[:pb + 1] + A[pa:]
                    self._reindex(ra)
                    self._reindex(rb)
                    self._touched = (ra, rb)
                    return delta
        return 0

    def _scan_inter(self, name: str, fn) -> tuple[int, int]:
        """Scan customers (rotating start) for the first improving move."""
        n = self.inst.n_nodes
        start = self._ptr[name]
        for off in range(n):
            u = (start + off) % n
            if u == self.dep or self.route_of[u] < 0:
                continue
            ra = self.route_of[u]
            d = fn(u)
            if d < 0:
                self._ptr[name] = u
                return d, ra
        return 0, -1

    # ---- debug validation ----
    def _debug_validate(self, label: str) -> None:
        from solver.validator import validate
        ids = self.inst.node_ids
        dep_id = self.inst.depot_id
        full = [[dep_id] + [ids[c] for c in r] + [dep_id] for r in self.routes if r]
        rep = validate(self.inst, full, claimed_total=self.cost)
        self.debug_checks += 1
        if not rep.feasible:
            raise AssertionError(f"Validation failed after {label}: {rep.violations[:5]}")
        for r, route in enumerate(self.routes):
            if self.loads[r] != sum(self.dem[c] for c in route):
                raise AssertionError(f"Cached load of route {r} is stale after {label}")

    # ---- main loop ----
    def run(self, deadline: float | None = None) -> bool:
        """First-improvement local search in MOVE_ORDER until no move
        improves (or the deadline passes). Returns True if it converged."""
        import time
        intra_ops = (("2-opt", two_opt_move), ("or-opt", or_opt_route))
        inter_ops = (("relocate", self._try_relocate), ("swap", self._try_swap),
                     ("2-opt*", self._try_two_opt_star))
        dirty = set(range(len(self.routes)))   # routes not yet intra-optimal
        converged = False
        it = 0
        while True:
            it += 1
            if deadline is not None and (it & 15) == 0 and time.perf_counter() >= deadline:
                break
            applied = None
            # Intra-route moves (only routes changed since they were last
            # found intra-optimal can contain an improving intra move).
            for name, op in intra_ops:
                for r in sorted(dirty):
                    d = self._intra(r, op)
                    if d < 0:
                        applied = (name, d, (r,))
                        break
                if applied:
                    break
            if not applied:
                dirty.clear()
                for name, fn in inter_ops:
                    d, ra = self._scan_inter(name, fn)
                    if d < 0:
                        applied = (name, d, None)
                        break
            if not applied:
                converged = True
                break
            name, d, _ = applied
            self.cost += d
            self.counts[name] += 1
            if name in ("relocate", "swap", "2-opt*"):
                dirty.update(self._touched)     # both changed routes
            if self.debug:
                self._debug_validate(f"{name} move #{self.counts[name]}")
        self.remove_empty_routes()
        if self.debug:
            self._debug_validate("final")
        return converged

    def remove_empty_routes(self) -> None:
        if any(not r for r in self.routes):
            self.routes = [r for r in self.routes if r]
            self.loads, self.pref = [], []
            for r in range(len(self.routes)):
                self.loads.append(0)
                self.pref.append([0])
                self._reindex(r)

    def to_solution(self):
        from solver.solution import Solution
        ids = self.inst.node_ids
        return Solution(self.inst, self.dist, [[ids[c] for c in r] for r in self.routes if r])


def local_search(solution, K: int = 20, debug: bool = False,
                 deadline: float | None = None):
    """Run the full local search on ``solution``; returns (new_solution, stats)."""
    ls = LocalSearch(solution, K=K, debug=debug)
    converged = ls.run(deadline)
    out = ls.to_solution()
    return out, {"counts": dict(ls.counts), "tracked_cost": ls.cost,
                 "converged": converged, "debug_checks": ls.debug_checks}
