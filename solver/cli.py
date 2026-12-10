"""Command-line entry point.

Usage:  python -m solver.cli Instance_1.vrp --time 30 --seed 42

Currently parses the instance and prints its statistics. ``--time`` and
``--seed`` are accepted for the future benchmark run but no optimization is
performed yet.
"""

from __future__ import annotations

import argparse
import sys
import time

from solver.parser import VRPParseError, parse_vrp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m solver.cli",
                                 description="CVRP instance stats (solver not yet implemented).")
    ap.add_argument("vrp_file", help="path to a standard CVRP .vrp file")
    ap.add_argument("--time", type=float, default=30.0,
                    help="optimization time limit in seconds (default 30; not used yet)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (default 42; not used yet)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        inst = parse_vrp(args.vrp_file)
    except (OSError, VRPParseError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    parse_s = time.perf_counter() - t0

    demands = [inst.demand_of(c) for c in inst.customer_ids]
    print(f"File:              {args.vrp_file}")
    print(f"Name:              {inst.name}")
    print(f"Edge weight type:  {inst.edge_weight_type}")
    print(f"Dimension:         {inst.dimension} nodes")
    print(f"Depot ID:          {inst.depot_id}  (from DEPOT_SECTION)")
    print(f"Customers:         {inst.n_customers}")
    print(f"Capacity:          {inst.capacity}")
    print(f"Total demand:      {inst.total_demand}")
    print(f"Min vehicles:      {inst.min_vehicles}  (ceil(total demand / capacity))")
    print(f"Demand min/max:    {min(demands)} / {max(demands)}")
    print(f"Parse time:        {parse_s * 1000:.1f} ms")
    print(f"Settings:          time limit {args.time:g} s, seed {args.seed} (solver not implemented yet)")
    for w in inst.warnings:
        print(f"Warning:           {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
