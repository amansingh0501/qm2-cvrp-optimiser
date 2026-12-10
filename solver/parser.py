"""Parser for standard (TSPLIB-style) single-depot CVRP ``.vrp`` files.

Accepts a filesystem path, raw bytes / str contents (e.g. a Streamlit upload),
or a binary/text file-like object. Tolerates tabs, extra whitespace, CRLF line
endings and ``KEY : value`` / ``KEY: value`` / ``KEY value`` header styles.

Original node IDs are preserved. The depot is read from DEPOT_SECTION and is
never assumed to be node 1.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Union

import numpy as np

Source = Union[str, os.PathLike, bytes, bytearray, io.IOBase]

_SECTIONS = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}
# Other TSPLIB sections we do not use; their data lines are skipped.
_IGNORED_SECTIONS = {
    "EDGE_WEIGHT_SECTION", "DISPLAY_DATA_SECTION", "FIXED_EDGES_SECTION",
    "TOUR_SECTION", "EDGE_DATA_SECTION",
}
_SUPPORTED_EDGE_WEIGHT_TYPES = {"EUC_2D"}


class VRPParseError(ValueError):
    """Raised when a file is not a compatible single-depot CVRP instance."""


@dataclass
class Instance:
    """A parsed CVRP instance.

    Node data is stored in file order. ``node_ids[k]`` is the original ID of
    the node at internal index ``k``; ``index_of`` maps IDs back to indices.
    """

    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    node_ids: list[int]
    coords: np.ndarray            # shape (n, 2), float64, file order
    demands: np.ndarray           # shape (n,), int64, file order
    depot_id: int
    index_of: dict[int, int] = field(repr=False)
    header: dict[str, str] = field(default_factory=dict, repr=False)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def depot_index(self) -> int:
        return self.index_of[self.depot_id]

    @property
    def customer_ids(self) -> list[int]:
        return [i for i in self.node_ids if i != self.depot_id]

    @property
    def n_customers(self) -> int:
        return self.n_nodes - 1

    @property
    def total_demand(self) -> int:
        return int(self.demands.sum() - self.demands[self.depot_index])

    @property
    def min_vehicles(self) -> int:
        """Lower bound on vehicles: ceil(total customer demand / capacity)."""
        return -(-self.total_demand // self.capacity)

    def demand_of(self, node_id: int) -> int:
        return int(self.demands[self.index_of[node_id]])

    def coord_of(self, node_id: int) -> tuple[float, float]:
        x, y = self.coords[self.index_of[node_id]]
        return float(x), float(y)


def _read_text(source: Source) -> str:
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif isinstance(source, str) and ("\n" in source or "\r" in source):
        return source  # already file contents
    elif isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fh:
            data = fh.read()
    elif hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            return data
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except (OSError, ValueError):
                pass
    else:
        raise VRPParseError(f"Unsupported input type: {type(source).__name__}")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise VRPParseError("Could not decode file contents as text.")


def _number(tok: str, what: str, line_no: int) -> float:
    try:
        return float(tok)
    except ValueError:
        raise VRPParseError(f"Line {line_no}: invalid number {tok!r} in {what}.") from None


def _int_value(tok: str, what: str, line_no: int) -> int:
    v = _number(tok, what, line_no)
    if v != int(v):
        raise VRPParseError(f"Line {line_no}: {what} must be an integer, got {tok!r}.")
    return int(v)


def parse_vrp(source: Source) -> Instance:
    """Parse a CVRP instance from a path, bytes, text contents or file object."""
    text = _read_text(source)

    header: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    coord_order: list[int] = []
    demands: dict[int, int] = {}
    depots: list[int] = []
    section: str | None = None
    depot_done = False

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        first = upper.split()[0].rstrip(":")

        if first == "EOF":
            break
        if first in _SECTIONS or first in _IGNORED_SECTIONS:
            section = first
            continue
        # Header line: "KEY : value", "KEY: value" or "KEY value". Data lines
        # always start with a number, so an alphabetic first token is a key.
        if first.replace("_", "").isalpha():
            if ":" in line:
                key, _, value = line.partition(":")
            else:
                key, _, value = line.partition(" ") if " " in line else line.partition("\t")
            header[key.strip().upper()] = value.strip()
            section = None
            continue

        toks = line.split()
        if section == "NODE_COORD_SECTION":
            if len(toks) < 3:
                raise VRPParseError(f"Line {line_no}: expected 'id x y' in NODE_COORD_SECTION.")
            nid = _int_value(toks[0], "node ID", line_no)
            if nid in coords:
                raise VRPParseError(f"Line {line_no}: duplicate node ID {nid} in NODE_COORD_SECTION.")
            coords[nid] = (_number(toks[1], "x coordinate", line_no),
                           _number(toks[2], "y coordinate", line_no))
            coord_order.append(nid)
        elif section == "DEMAND_SECTION":
            if len(toks) < 2:
                raise VRPParseError(f"Line {line_no}: expected 'id demand' in DEMAND_SECTION.")
            nid = _int_value(toks[0], "node ID", line_no)
            if nid in demands:
                raise VRPParseError(f"Line {line_no}: duplicate node ID {nid} in DEMAND_SECTION.")
            demands[nid] = _int_value(toks[1], "demand", line_no)
        elif section == "DEPOT_SECTION":
            for tok in toks:
                v = _int_value(tok, "depot ID", line_no)
                if v == -1:
                    depot_done = True
                    break
                if not depot_done:
                    depots.append(v)
        elif section in _IGNORED_SECTIONS:
            continue
        else:
            raise VRPParseError(f"Line {line_no}: unexpected content outside any section: {line!r}")

    # ---- header checks ----
    for key in ("DIMENSION", "CAPACITY"):
        if key not in header:
            raise VRPParseError(f"Missing required header field {key}.")
    dimension = _int_value(header["DIMENSION"].split()[0], "DIMENSION", 0)
    capacity = _int_value(header["CAPACITY"].split()[0], "CAPACITY", 0)
    if capacity <= 0:
        raise VRPParseError(f"CAPACITY must be positive, got {capacity}.")
    ptype = header.get("TYPE", "CVRP").split()[0].upper() if header.get("TYPE") else "CVRP"
    if ptype != "CVRP":
        raise VRPParseError(f"Unsupported problem TYPE {ptype!r}; only CVRP is supported.")
    ewt = header.get("EDGE_WEIGHT_TYPE", "").split()
    ewt = ewt[0].upper() if ewt else ""
    if ewt not in _SUPPORTED_EDGE_WEIGHT_TYPES:
        raise VRPParseError(
            f"Unsupported EDGE_WEIGHT_TYPE {ewt or '(missing)'!r}; only EUC_2D is supported.")

    # ---- section checks ----
    if not coords:
        raise VRPParseError("NODE_COORD_SECTION is missing or empty.")
    if not demands:
        raise VRPParseError("DEMAND_SECTION is missing or empty.")
    if not depots:
        raise VRPParseError("DEPOT_SECTION is missing or lists no depot.")
    if len(depots) > 1:
        raise VRPParseError(f"Multiple depots {depots}; only single-depot CVRP is supported.")
    if len(coords) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension} but NODE_COORD_SECTION has {len(coords)} nodes.")
    if set(demands) != set(coords):
        missing = sorted(set(coords) - set(demands))[:10]
        extra = sorted(set(demands) - set(coords))[:10]
        raise VRPParseError(
            f"DEMAND_SECTION IDs do not match NODE_COORD_SECTION IDs "
            f"(missing demand for {missing}, unknown IDs {extra}).")
    depot_id = depots[0]
    if depot_id not in coords:
        raise VRPParseError(f"Depot ID {depot_id} has no coordinates.")

    warnings: list[str] = []
    neg = [i for i, d in demands.items() if d < 0]
    if neg:
        raise VRPParseError(f"Negative demand for node(s) {neg[:10]}.")
    if demands[depot_id] != 0:
        warnings.append(f"Depot {depot_id} has nonzero demand {demands[depot_id]}; it is ignored.")
    too_big = [i for i, d in demands.items() if i != depot_id and d > capacity]
    if too_big:
        warnings.append(
            f"Customer(s) {too_big[:10]} have demand above capacity {capacity}; "
            "no feasible solution exists under this capacity.")

    node_ids = coord_order
    return Instance(
        name=header.get("NAME", "").strip() or "(unnamed)",
        dimension=dimension,
        capacity=capacity,
        edge_weight_type=ewt,
        node_ids=node_ids,
        coords=np.array([coords[i] for i in node_ids], dtype=np.float64),
        demands=np.array([demands[i] for i in node_ids], dtype=np.int64),
        depot_id=depot_id,
        index_of={nid: k for k, nid in enumerate(node_ids)},
        header=header,
        warnings=warnings,
    )
