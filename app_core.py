"""Non-UI helpers for the Streamlit app.

This module only *calls* the solver package; it does not change any solver
logic. ``run_pipeline`` is the exact sequence used in development tests:
construct_best -> intra_route_improve -> local_search(K=20), with the time
limit passed to the solver's own deadline parameters.
"""

from __future__ import annotations

import dataclasses
import io
import json
import time

import pandas as pd
import plotly.graph_objects as go

from solver.construct import construct_best
from solver.distance import build_distance_matrix
from solver.local_search import intra_route_improve, local_search
from solver.validator import validate_solution

# Default benchmark mode (fixed): original capacity, unlimited homogeneous
# fleet, total integer distance, no extra constraints, 30 s limit, seed 42.
BENCHMARK = {"time_limit": 30.0, "seed": 42}

# Theme colours
BG, BG2 = "#14120F", "#1F1B16"
GOLD, YELLOW, IVORY = "#D4A017", "#FFC83D", "#F5EBD7"
MUTED = "#B8AD98"
ROUTE_PALETTE = [
    "#D4A017", "#2BB3A3", "#E8853D", "#C9A227", "#3FA7D6", "#F0B45B",
    "#B8651B", "#5FC9B8", "#E2C275", "#D9653B", "#8FBF6A", "#A97C50",
]


# ----------------------------------------------------------------------------
# Solving
# ----------------------------------------------------------------------------
def scenario_instance(instance, capacity: int):
    """Copy of the parsed instance with a different vehicle capacity."""
    return dataclasses.replace(instance, capacity=int(capacity), warnings=[])


def run_pipeline(instance, time_limit: float, seed: int, progress=None) -> dict:
    """Run the solver once from scratch.

    The elapsed optimisation time covers distance-matrix construction,
    construction heuristics and local search (monotonic ``perf_counter``).
    Post-run validation is excluded. ``time_to_best`` is the elapsed time at
    the end of the last stage that produced a new best solution (stage-level
    resolution). The current solver is deterministic: ``seed`` is recorded
    but has no effect.
    """
    def tick(frac, label):
        if progress:
            progress(frac, label, time.perf_counter() - t0)

    t0 = time.perf_counter()
    deadline = t0 + float(time_limit)
    tick(0.05, "Building distance matrix")
    dist = build_distance_matrix(instance)

    tick(0.15, "Constructing initial routes (Clarke-Wright, sweep, nearest neighbour)")
    sol, cons = construct_best(instance, dist, deadline=deadline)
    best_cost = sol.total_cost
    t_best = time.perf_counter() - t0
    stages = [("Construction", sol.total_cost, t_best)]
    method = next(r.method for r in cons if r.solution is sol)

    tick(0.45, "Improving within routes (2-opt, Or-opt)")
    intra_route_improve(sol, deadline=deadline)
    t = time.perf_counter() - t0
    stages.append(("Intra-route", sol.total_cost, t))
    if sol.total_cost < best_cost:
        best_cost, t_best = sol.total_cost, t

    tick(0.7, "Improving between routes (relocate, swap, 2-opt*)")
    best, st = local_search(sol, K=20, deadline=deadline)
    t = time.perf_counter() - t0
    stages.append(("Inter-route", best.total_cost, t))
    if best.total_cost < best_cost:
        best_cost, t_best = best.total_cost, t
    elapsed = time.perf_counter() - t0

    tick(0.95, "Validating independently")
    report = validate_solution(best)
    tick(1.0, "Done")
    return {
        "solution": best,
        "report": report,
        "elapsed": elapsed,
        "time_to_best": t_best,
        "stages": stages,
        "construction_method": method,
        "move_counts": st["counts"],
        "converged": st["converged"],
        "time_limit": float(time_limit),
        "seed": int(seed),
        "capacity": int(instance.capacity),
    }


# ----------------------------------------------------------------------------
# Tables and summaries
# ----------------------------------------------------------------------------
def vehicle_table(solution) -> pd.DataFrame:
    rows = solution.route_table()
    return pd.DataFrame({
        "Vehicle": [r["vehicle"] for r in rows],
        "Stops": [r["stops"] for r in rows],
        "Distance": [r["distance"] for r in rows],
        "Load": [r["load"] for r in rows],
        "Capacity": [r["capacity"] for r in rows],
        "Utilisation %": [round(100 * r["utilization"], 1) for r in rows],
        "Sequence": [" → ".join(map(str, r["sequence"])) for r in rows],
    })


def avg_utilisation(solution) -> float:
    cap = solution.instance.capacity
    loads = [l for r, l in zip(solution.routes, solution.loads) if r]
    return 100 * sum(loads) / (cap * len(loads)) if loads else 0.0


def solution_text(solution) -> str:
    out = io.StringIO()
    for k, r in enumerate([r for r in solution.routes if r], start=1):
        out.write(f"Route #{k}: {' '.join(map(str, r))}\n")
    out.write(f"Cost {solution.total_cost}\n")
    return out.getvalue()


def summary_json(result: dict, mode: str, file_name: str) -> str:
    sol, rep = result["solution"], result["report"]
    return json.dumps({
        "file": file_name,
        "instance": sol.instance.name,
        "mode": mode,
        "capacity": result["capacity"],
        "time_limit_s": result["time_limit"],
        "seed": result["seed"],
        "seed_note": "solver is deterministic; seed has no effect",
        "total_distance": sol.total_cost,
        "vehicles": sol.n_vehicles,
        "elapsed_optimisation_s": round(result["elapsed"], 4),
        "time_to_best_s": round(result["time_to_best"], 4),
        "feasible": rep.feasible,
        "violations": rep.violations,
        "validator_total_distance": rep.total_distance,
        "construction_method": result["construction_method"],
        "improving_moves": result["move_counts"],
        "routes": [[sol.instance.depot_id, *r, sol.instance.depot_id]
                   for r in sol.routes if r],
    }, indent=2)


# ----------------------------------------------------------------------------
# Route map
# ----------------------------------------------------------------------------
def route_map(solution, highlight: int | None = None, height: int = 640) -> go.Figure:
    """Plotly map: depot star, customers sized by demand, one line per route.

    ``highlight`` is a 1-based vehicle number to emphasise (others fade).
    """
    inst = solution.instance
    routes = [r for r in solution.routes if r]
    dx, dy = inst.coord_of(inst.depot_id)
    fig = go.Figure()

    for v, r in enumerate(routes, start=1):
        xs, ys = [dx], [dy]
        for c in r:
            x, y = inst.coord_of(c)
            xs.append(x)
            ys.append(y)
        xs.append(dx)
        ys.append(dy)
        colour = ROUTE_PALETTE[(v - 1) % len(ROUTE_PALETTE)]
        if highlight is None:
            line, opacity = dict(color=colour, width=1.6), 0.9
        elif v == highlight:
            line, opacity = dict(color=YELLOW, width=4), 1.0
        else:
            line, opacity = dict(color=colour, width=1), 0.12
        fig.add_trace(go.Scattergl(
            x=xs, y=ys, mode="lines", line=line, opacity=opacity,
            name=f"Vehicle {v}", hoverinfo="skip", showlegend=False))

    # Customers (one trace; hover carries id, demand, vehicle, position)
    cx, cy, size, data, colours = [], [], [], [], []
    dmax = max(int(inst.demands.max()), 1)
    for v, r in enumerate(routes, start=1):
        for pos, c in enumerate(r, start=1):
            x, y = inst.coord_of(c)
            q = inst.demand_of(c)
            cx.append(x)
            cy.append(y)
            size.append(5 + 9 * q / dmax)
            data.append((c, q, v, pos, len(r)))
            if highlight is None or v == highlight:
                colours.append(YELLOW if v == highlight else IVORY)
            else:
                colours.append("rgba(245,235,215,0.25)")
    fig.add_trace(go.Scattergl(
        x=cx, y=cy, mode="markers", name="Customers",
        marker=dict(size=size, color=colours, line=dict(width=0.5, color=BG)),
        customdata=data,
        hovertemplate=("<b>Customer %{customdata[0]}</b><br>Demand %{customdata[1]}"
                       "<br>Vehicle %{customdata[2]}"
                       "<br>Stop %{customdata[3]} of %{customdata[4]}<extra></extra>"),
        showlegend=False))

    fig.add_trace(go.Scatter(
        x=[dx], y=[dy], mode="markers", name="Depot",
        marker=dict(symbol="star", size=24, color=GOLD, line=dict(width=1.5, color=YELLOW)),
        hovertemplate=f"<b>Depot {inst.depot_id}</b><br>({dx:g}, {dy:g})<extra></extra>",
        showlegend=False))

    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor=BG, plot_bgcolor=BG2,
        font=dict(family="Inter, sans-serif", color=IVORY),
        margin=dict(l=10, r=10, t=10, b=10),
        hoverlabel=dict(bgcolor=BG2, bordercolor=GOLD, font=dict(color=IVORY)),
        dragmode="pan",
    )
    axis = dict(showgrid=True, gridcolor="#2B261F", zeroline=False, color=MUTED)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, scaleanchor="x", scaleratio=1)
    return fig


def scenario_chart(scenarios: list[dict]) -> go.Figure:
    from plotly.subplots import make_subplots
    names = [s["name"] for s in scenarios]
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Total distance", "Vehicles used", "Avg utilisation %"))
    metrics = [("distance", GOLD), ("vehicles", "#2BB3A3"), ("utilisation", "#E8853D")]
    for col, (key, colour) in enumerate(metrics, start=1):
        vals = [s[key] for s in scenarios]
        fig.add_trace(go.Bar(
            x=names, y=vals, marker_color=colour, showlegend=False,
            text=[f"{v:,.1f}" if key == "utilisation" else f"{v:,}" for v in vals],
            textposition="outside", textfont=dict(color=IVORY),
            hovertemplate="%{x}<br>%{y}<extra></extra>"), row=1, col=col)
    fig.update_layout(
        template="plotly_dark", height=380, paper_bgcolor=BG, plot_bgcolor=BG2,
        font=dict(family="Inter, sans-serif", color=IVORY),
        margin=dict(l=10, r=10, t=40, b=10))
    fig.update_annotations(font=dict(color=GOLD, size=14))
    fig.update_xaxes(color=MUTED, tickangle=-20)
    fig.update_yaxes(color=MUTED, gridcolor="#2B261F")
    return fig
