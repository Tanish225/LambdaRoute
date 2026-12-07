"""
Optical backbone topology extracted directly from the BalkanCom 2022 dataset.

The 14-node, 22-link mesh topology matches the physical network paths (`hops_id`
and `link_len`) present in data/balkancom2022/.
"""
import ast

import networkx as nx
import pandas as pd

# Canonical 14-node, 22-link backbone extracted from BalkanCom 2022 (`hops_id`, `link_len`)
BACKBONE_14_EDGES = [
    (1, 2, 160), (1, 3, 160),
    (2, 4, 40),
    (3, 5, 40),
    (4, 5, 80), (4, 6, 240),
    (5, 6, 240), (5, 7, 240), (5, 9, 240),
    (6, 8, 240),
    (7, 8, 240), (7, 12, 240),
    (8, 10, 160),
    (9, 12, 240), (9, 14, 240),
    (10, 11, 40), (10, 12, 40),
    (11, 12, 40), (11, 13, 320),
    (12, 13, 240), (12, 14, 240),
    (13, 14, 240),
]


def build_topology_from_dataset(df: pd.DataFrame) -> nx.Graph:
    """Reconstruct the exact node/link topology graph from dataset path records."""
    g = nx.Graph()
    seen_edges: dict[tuple[int, int], float] = {}
    for hops_raw, lens_raw in zip(df["hops_id"], df["link_len"], strict=False):
        hops = ast.literal_eval(hops_raw) if isinstance(hops_raw, str) else list(hops_raw)
        lens = ast.literal_eval(lens_raw) if isinstance(lens_raw, str) else list(lens_raw)
        for u, v, length_km in zip(hops[:-1], hops[1:], lens, strict=False):
            edge = (min(int(u), int(v)), max(int(u), int(v)))
            seen_edges[edge] = float(length_km)
    for (u, v), length_km in sorted(seen_edges.items()):
        g.add_edge(u, v, length_km=length_km)
    return g


def build_topology(df: pd.DataFrame | None = None) -> nx.Graph:
    """Build the 14-node, 22-link backbone topology (from df if provided)."""
    if df is not None and {"hops_id", "link_len"}.issubset(df.columns):
        return build_topology_from_dataset(df)
    g = nx.Graph()
    for u, v, length_km in BACKBONE_14_EDGES:
        g.add_edge(u, v, length_km=float(length_km))
    return g
