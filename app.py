"""Streamlit decision-support app for the capacitated vehicle routing problem.

Run locally:  streamlit run app.py
Uploads are processed in memory and kept per browser session.
"""

from __future__ import annotations

import hashlib
import html

import streamlit as st

from app_core import (BENCHMARK, avg_utilisation, route_map, run_pipeline,
                      scenario_chart, scenario_instance, solution_text,
                      summary_json, vehicle_table)
from solver.parser import VRPParseError, parse_vrp

st.set_page_config(page_title="Gold Route Optimiser", page_icon="🚚", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, input, textarea, button, label {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
.block-container { padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1400px; }
h1, h2, h3, h4 { color: #D4A017 !important; font-family: 'Inter', sans-serif !important; letter-spacing: .2px; }
.app-title { font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.6rem !important;
  font-weight: 700 !important; color: #D4A017 !important; margin: 0 !important; line-height: 1.15 !important; }
.app-sub { color: #E6DCC6; font-size: 1.02rem; margin: .35rem 0 1.1rem 0; }
.gold-rule { height: 2px; border: 0; margin: 0 0 1.2rem 0;
  background: linear-gradient(90deg, #D4A017, #FFC83D 40%, rgba(212,160,23,0) 100%); }
.card { background: #1F1B16; border: 1px solid rgba(212,160,23,.55); border-radius: 12px;
  padding: 1rem 1.1rem; margin-bottom: .8rem; }
.card h4 { margin: 0 0 .4rem 0; font-size: 1.02rem; }
.card p, .card li { color: #F5EBD7; margin: .2rem 0; font-size: .95rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: .75rem; margin: .4rem 0 1rem 0; }
.kpi { background: #1F1B16; border: 1px solid rgba(212,160,23,.55); border-radius: 12px;
  padding: .85rem 1rem; min-width: 0; }
.kpi .label { color: #CFC3AA; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
.kpi .value { color: #F5EBD7; font-size: 1.45rem; font-weight: 700; margin-top: .2rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi .note { color: #CFC3AA; font-size: .75rem; margin-top: .15rem; }
.badge { display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-weight: 700;
  font-size: .95rem; }
.badge-ok { background: #1E4D2B; color: #C9F5D3; border: 1px solid #3FA35B; }
.badge-bad { background: #5A1E1E; color: #FFD6D6; border: 1px solid #D9534F; }
.mode-tag { display: inline-block; padding: .18rem .65rem; border-radius: 6px; font-size: .78rem;
  font-weight: 700; letter-spacing: .08em; text-transform: uppercase; margin-bottom: .3rem; }
.mode-bench { background: #D4A017; color: #14120F; }
.mode-scen { background: #2BB3A3; color: #0E1412; }
.muted { color: #CFC3AA; font-size: .88rem; }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(212,160,23,.35); }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #D4A017 !important; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; transition: all .15s ease; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: #D4A017 !important; color: #14120F !important; border: 1px solid #FFC83D !important;
  font-weight: 700 !important; font-size: 1.05rem !important; padding: .7rem 1rem !important; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: #FFC83D !important; color: #14120F !important;
  box-shadow: 0 0 0 3px rgba(255,200,61,.25); transform: translateY(-1px); }
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
  border-color: #FFC83D !important; color: #FFC83D !important; }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid rgba(212,160,23,.35); }
.stTabs [data-baseweb="tab"] { padding: .5rem .9rem; color: #E6DCC6; }
.stTabs [aria-selected="true"] { color: #FFC83D !important; }
</style>
""", unsafe_allow_html=True)


def card(title: str, body_html: str) -> str:
    return f'<div class="card"><h4>{title}</h4>{body_html}</div>'


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown('<div class="app-title">Gold Route Optimiser</div>'
            '<p class="app-sub">Upload a CVRP instance and get capacity-feasible delivery routes '
            'that minimise total travel distance, then explore what-if scenarios.</p>'
            '<hr class="gold-rule">', unsafe_allow_html=True)

ss = st.session_state
for key, default in (("file_key", None), ("instance", None), ("file_name", None),
                     ("last", None), ("benchmark", None), ("scenarios", []),
                     ("parse_error", None)):
    ss.setdefault(key, default)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Input")
    upload = st.file_uploader("Upload a CVRP .vrp file", type=None,
                              help="Standard TSPLIB-style CVRP file with EUC_2D coordinates, "
                                   "DEMAND_SECTION and DEPOT_SECTION. Any file name is accepted.")
    if upload is not None:
        data = upload.getvalue()
        key = (upload.name, hashlib.sha1(data).hexdigest())
        if key != ss.file_key:            # new file: parse in memory, reset results
            ss.file_key, ss.file_name = key, upload.name
            ss.last, ss.benchmark, ss.scenarios = None, None, []
            try:
                ss.instance, ss.parse_error = parse_vrp(data), None
            except VRPParseError as e:
                ss.instance, ss.parse_error = None, str(e)
            except Exception as e:        # unexpected content
                ss.instance, ss.parse_error = None, f"Unexpected error while reading the file: {e}"
    else:
        ss.file_key = ss.instance = ss.file_name = ss.parse_error = None
        ss.last, ss.benchmark, ss.scenarios = None, None, []

    inst = ss.instance
    st.markdown("## Mode")
    mode = st.radio("Mode", ["Benchmark", "Scenario"], horizontal=True, label_visibility="collapsed",
                    help="Benchmark: fixed default settings. Scenario: what-if changes; results "
                         "are kept separate from the benchmark.")
    st.markdown("## Settings")
    orig_cap = int(inst.capacity) if inst else 0
    if mode == "Benchmark":
        st.caption("🔒 Benchmark settings are fixed: original capacity, unlimited identical "
                   "vehicles, total integer distance, 30 s limit, seed 42.")
        time_limit = st.number_input("Time limit (s)", value=BENCHMARK["time_limit"], disabled=True)
        seed = st.number_input("Seed", value=BENCHMARK["seed"], disabled=True)
        capacity = st.number_input("Vehicle capacity", value=orig_cap, disabled=True)
        scen_name = None
    else:
        time_limit = st.number_input("Time limit (s)", min_value=1.0, max_value=30.0,
                                     value=30.0, step=1.0)
        seed = st.number_input("Seed", min_value=0, value=42, step=1,
                               help="Recorded for reproducibility. The current solver is "
                                    "deterministic, so the seed does not change the result.")
        capacity = st.number_input("Vehicle capacity", min_value=1, value=max(orig_cap, 1),
                                   step=max(1, orig_cap // 20) if orig_cap else 1,
                                   help="Change the capacity of every vehicle for this scenario.")
        if inst:
            st.caption(f"Original capacity: {orig_cap} ({100 * (capacity - orig_cap) / orig_cap:+.0f}%)")
        scen_name = st.text_input("Scenario name",
                                  value=f"Capacity {int(capacity)}" if inst else "")
    st.write("")
    go_clicked = st.button("Optimise routes", type="primary", width="stretch",
                           disabled=inst is None, icon="✨")
    st.markdown('<p class="muted">Uploads stay in this browser session only.</p>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Empty / error states
# ----------------------------------------------------------------------------
if ss.parse_error:
    st.error(f"**We couldn't read “{html.escape(ss.file_name or 'this file')}”.** "
             "Please upload a standard single-depot CVRP `.vrp` file with EUC_2D coordinates.")
    with st.expander("Details"):
        st.code(ss.parse_error, language=None)
    st.stop()

if inst is None:
    st.markdown(card("Get started", """
      <ol>
        <li>Upload a CVRP <code>.vrp</code> file in the sidebar (TSPLIB format with
            <code>NODE_COORD_SECTION</code>, <code>DEMAND_SECTION</code> and <code>DEPOT_SECTION</code>).</li>
        <li>Keep <b>Benchmark</b> mode for the standard run (original capacity, 30 s, seed 42),
            or switch to <b>Scenario</b> to test a different vehicle capacity.</li>
        <li>Click <b>Optimise routes</b>. Explore the route map, vehicle details and scenario
            comparison, and download the plan.</li>
      </ol>"""), unsafe_allow_html=True)
    st.stop()

st.markdown(card(f"Instance: {html.escape(inst.name)}",
                 f"<p>{inst.n_customers} customers · depot node {inst.depot_id} · capacity "
                 f"{inst.capacity} · total demand {inst.total_demand:,} · at least "
                 f"{inst.min_vehicles} vehicles needed</p>"), unsafe_allow_html=True)
for w in inst.warnings:
    st.warning(w)

# ----------------------------------------------------------------------------
# Solve
# ----------------------------------------------------------------------------
if go_clicked:
    run_inst = inst if mode == "Benchmark" else scenario_instance(inst, int(capacity))
    too_big = [c for c in run_inst.customer_ids if run_inst.demand_of(c) > run_inst.capacity]
    if too_big:
        st.error(f"Capacity {run_inst.capacity} is smaller than the largest customer demand "
                 f"({max(run_inst.demand_of(c) for c in too_big)}). No feasible plan exists; "
                 "please raise the capacity.")
    else:
        bar = st.progress(0.0, text="Starting…")

        def on_progress(frac, label, elapsed):
            bar.progress(min(frac, 1.0), text=f"{label} · elapsed {elapsed:.2f} s")

        res = run_pipeline(run_inst, time_limit, int(seed), progress=on_progress)
        bar.empty()
        res["mode"] = mode
        if mode == "Benchmark":
            ss.benchmark = res
        else:
            sol = res["solution"]
            name = (scen_name or f"Scenario {len(ss.scenarios) + 1}").strip()
            existing = {s["name"] for s in ss.scenarios}
            base, k = name, 2
            while name in existing:
                name, k = f"{base} ({k})", k + 1
            res["name"] = name
            ss.scenarios.append({
                "name": name, "capacity": res["capacity"], "distance": sol.total_cost,
                "vehicles": sol.n_vehicles, "utilisation": round(avg_utilisation(sol), 1),
                "feasible": res["report"].feasible, "elapsed": res["elapsed"],
            })
        ss.last = res

res = ss.last
if res is None:
    st.info("Ready. Choose a mode and click **Optimise routes** in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------------
sol, rep = res["solution"], res["report"]
tag = ('<span class="mode-tag mode-bench">Benchmark result</span>' if res["mode"] == "Benchmark"
       else f'<span class="mode-tag mode-scen">Scenario result · {html.escape(res.get("name", ""))}</span>')
badge = ('<span class="badge badge-ok">✓ Feasible</span>' if rep.feasible
         else '<span class="badge badge-bad">✗ Infeasible</span>')


def kpi(label, value, note=""):
    return (f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
            f'<div class="note">{note}</div></div>')


st.markdown(tag + '<div class="kpi-grid">' +
            kpi("Total distance", f"{sol.total_cost:,}", "sum of integer edge distances") +
            kpi("Vehicles used", f"{sol.n_vehicles}", f"capacity {res['capacity']}") +
            kpi("Avg utilisation", f"{avg_utilisation(sol):.1f}%", "load ÷ capacity per vehicle") +
            kpi("Solve time", f"{res['elapsed']:.2f} s", f"limit {res['time_limit']:g} s") +
            kpi("Time to best", f"{res['time_to_best']:.2f} s", "end of last improving stage") +
            kpi("Feasibility", badge, "independent validator") +
            '</div>', unsafe_allow_html=True)
if not rep.feasible:
    st.error("The validator found problems: " + "; ".join(rep.violations[:5]))

tab_map, tab_veh, tab_scen, tab_dl = st.tabs(
    ["Route map", "Vehicle details", "Scenario comparison", "Downloads"])

# ----------------------------------------------------------------------------
# Route map
# ----------------------------------------------------------------------------
with tab_map:
    table = vehicle_table(sol)
    options = ["All vehicles"] + [
        f"Vehicle {v} · {s} stops · {d:,} distance"
        for v, s, d in zip(table["Vehicle"], table["Stops"], table["Distance"])]
    c1, c2 = st.columns([2, 3])
    with c1:
        choice = st.selectbox("Highlight a vehicle", options, index=0)
    hl = None if choice == "All vehicles" else int(choice.split()[1])
    with c2:
        if hl:
            row = table[table["Vehicle"] == hl].iloc[0]
            st.markdown(f'<p class="muted" style="margin-top:2rem">Vehicle {hl}: load '
                        f'{row["Load"]}/{row["Capacity"]} ({row["Utilisation %"]}%) · '
                        f'distance {row["Distance"]:,}</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="muted" style="margin-top:2rem">★ depot · dots are customers '
                        '(size = demand) · hover for details · scroll to zoom, drag to pan</p>',
                        unsafe_allow_html=True)
    st.plotly_chart(route_map(sol, highlight=hl), width="stretch",
                    config={"displaylogo": False, "scrollZoom": True})

# ----------------------------------------------------------------------------
# Vehicle details
# ----------------------------------------------------------------------------
with tab_veh:
    st.markdown("### Vehicle details")
    st.caption("Click a column header to sort. Sequences start and end at the depot.")
    st.dataframe(
        table, hide_index=True, width="stretch", height=min(640, 38 + 35 * len(table)),
        column_config={
            "Vehicle": st.column_config.NumberColumn("Vehicle", width="small"),
            "Stops": st.column_config.NumberColumn("Stops", width="small"),
            "Distance": st.column_config.NumberColumn("Distance", format="%d"),
            "Load": st.column_config.NumberColumn("Load", format="%d"),
            "Capacity": st.column_config.NumberColumn("Capacity", format="%d"),
            "Utilisation %": st.column_config.ProgressColumn(
                "Utilisation", min_value=0, max_value=100, format="%.1f%%"),
            "Sequence": st.column_config.TextColumn("Sequence", width="large"),
        })

# ----------------------------------------------------------------------------
# Scenario comparison
# ----------------------------------------------------------------------------
with tab_scen:
    st.markdown("### Scenario comparison")
    st.caption("Scenarios are what-if runs with changed settings. They are shown separately "
               "and are never mixed with the benchmark result.")
    b = ss.benchmark
    if b:
        bs = b["solution"]
        st.markdown(card("Benchmark reference (not a scenario)",
                         f"<p>Capacity {b['capacity']} · distance <b>{bs.total_cost:,}</b> · "
                         f"{bs.n_vehicles} vehicles · avg utilisation {avg_utilisation(bs):.1f}% · "
                         f"{b['elapsed']:.2f} s</p>"), unsafe_allow_html=True)
    if not ss.scenarios:
        st.info("No scenarios saved yet. Switch the sidebar to **Scenario** mode, change the "
                "capacity and click **Optimise routes**. Each run is saved here.")
    else:
        scen = ss.scenarios
        for start in range(0, len(scen), 4):
            cols = st.columns(4)
            for col, s in zip(cols, scen[start:start + 4]):
                ok = "✓ feasible" if s["feasible"] else "✗ infeasible"
                col.markdown(card(f"Scenario · {html.escape(s['name'])}",
                                  f"<p>Capacity <b>{s['capacity']}</b></p>"
                                  f"<p>Distance <b>{s['distance']:,}</b></p>"
                                  f"<p>Vehicles <b>{s['vehicles']}</b></p>"
                                  f"<p>Avg utilisation <b>{s['utilisation']}%</b></p>"
                                  f"<p class='muted'>{ok} · {s['elapsed']:.2f} s</p>"),
                             unsafe_allow_html=True)
        st.plotly_chart(scenario_chart(scen), width="stretch", config={"displaylogo": False})
        if st.button("Clear saved scenarios"):
            ss.scenarios = []
            st.rerun()

# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------
with tab_dl:
    st.markdown("### Downloads")
    label = "benchmark" if res["mode"] == "Benchmark" else "scenario"
    stem = f"{inst.name}_{label}"
    c1, c2, c3 = st.columns(3)
    c1.download_button("Routes (.sol)", solution_text(sol), file_name=f"{stem}.sol",
                       mime="text/plain", width="stretch")
    c2.download_button("Vehicle table (.csv)", table.to_csv(index=False), file_name=f"{stem}_vehicles.csv",
                       mime="text/csv", width="stretch")
    c3.download_button("Run summary (.json)", summary_json(res, res["mode"], ss.file_name or ""),
                       file_name=f"{stem}_summary.json", mime="application/json", width="stretch")
    with st.expander("Run details"):
        st.markdown(f"- Construction: **{res['construction_method']}**\n"
                    f"- Stages (distance at elapsed time): " +
                    ", ".join(f"{n} {c:,} @ {t:.3f} s" for n, c, t in res["stages"]) +
                    f"\n- Improving moves: {res['move_counts']}\n"
                    f"- Settings: time limit {res['time_limit']:g} s, seed {res['seed']} "
                    f"(deterministic solver; seed has no effect), capacity {res['capacity']}\n"
                    f"- Validator recomputed distance: {rep.total_distance:,}")
