"""
QoT-aware dynamic Routing & Spectrum Assignment (RSA) on the 14-node backbone.

For each Poisson connection request (source, destination, requested traffic):
  1. Compute K shortest paths by fiber length.
  2. Scan adaptive modulation orders (64QAM -> 32QAM -> 16QAM -> 8QAM -> QPSK -> BPSK)
     and find the first free wavelength (First-Fit with wavelength continuity).
  3. Inspect live adjacent-channel occupancy on the path to compute real guardbands
     and neighbor interference features.
  4. Query the ML QoT estimator in either:
       - "mean" mode (point-estimate OSNR margin >= 0 dB),
       - "risk_aware" mode (calibrated 10th-percentile lower bound >= 0 dB), or
       - "fixed_qpsk" mode (conservative QPSK/BPSK only, lower bound >= 0 dB).
"""
import heapq
import math
from itertools import islice, pairwise

import networkx as nx
import numpy as np

from dataset import make_lightpath_features

MOD_ORDERS = (64, 32, 16, 8, 4, 2)
BASE_CHANNEL_SPACING_GHZ = 50.0


class MLQoTChecker:
    """Batch-capable ML QoT admission checker supporting point and risk-aware modes."""

    def __init__(self, model, mode: str = "risk_aware"):
        if mode not in ("mean", "risk_aware", "fixed_qpsk"):
            raise ValueError("mode must be 'mean', 'risk_aware', or 'fixed_qpsk'")
        self.model = model
        self.mode = mode

    def check(self, feature_rows: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        preds = self.model.predict_array(np.asarray(feature_rows, dtype=float))
        score = preds["osnr_margin_db"] if self.mode == "mean" else preds["osnr_q10_db"]
        return score >= 0.0, score


def k_shortest_paths(graph: nx.Graph, s, d, k: int) -> list[list]:
    return list(islice(nx.shortest_simple_paths(graph, s, d, weight="length_km"), k))


def path_edges(path: list) -> list[tuple]:
    return [tuple(sorted((u, v))) for u, v in pairwise(path)]


def path_link_lengths(graph: nx.Graph, path: list) -> list[float]:
    return [float(graph[u][v]["length_km"]) for u, v in pairwise(path)]


def _neighbor_state(occ_info: dict, edges: list[tuple], wl: int, offset: int, n_wavelengths: int):
    """Inspect adjacent wavelength slot (wl + offset) along a candidate path."""
    nbr_wl = wl + offset
    if nbr_wl < 0 or nbr_wl >= n_wavelengths:
        return 100.0, 50.0, 2
    max_traffic, max_const = 0.0, 2
    occupied = False
    for e in edges:
        state = occ_info[e].get(nbr_wl)
        if state is not None:
            occupied = True
            tr, co = state
            max_traffic = max(max_traffic, tr)
            max_const = max(max_const, co)
    if not occupied:
        return 75.0, 50.0, 2
    return 12.5, max_traffic, max_const


def simulate_rsa(
    graph: nx.Graph,
    checker: MLQoTChecker,
    offered_load_erlang: float,
    n_requests: int = 2000,
    k_paths: int = 3,
    n_wavelengths: int = 40,
    seed: int = 7,
) -> dict:
    """
    Simulate dynamic Poisson arrivals on `graph` and return blocking probability,
    accepted throughput (Tbps), average spectral efficiency, and mean predicted margin.
    """
    rng = np.random.default_rng(seed)
    nodes = list(graph.nodes)
    occ = {tuple(sorted(e)): np.zeros(n_wavelengths, dtype=bool) for e in graph.edges}
    occ_info: dict[tuple, dict[int, tuple[float, int]]] = {e: {} for e in occ}
    path_cache: dict[tuple, list[list]] = {}
    departures: list[tuple[float, int, list[tuple], int]] = []

    seq = 0
    t = 0.0
    blocked = 0
    accepted_gbps = 0.0
    total_requested_gbps = 0.0
    bits_list: list[float] = []
    margin_list: list[float] = []

    allowed_mods = (4, 2) if checker.mode == "fixed_qpsk" else MOD_ORDERS
    volume_choices = (100.0, 150.0, 200.0, 300.0, 400.0)

    for _ in range(n_requests):
        t += float(rng.exponential(1.0 / offered_load_erlang))
        while departures and departures[0][0] <= t:
            _, _, edges, wl = heapq.heappop(departures)
            for e in edges:
                occ[e][wl] = False
                occ_info[e].pop(wl, None)

        i, j = rng.choice(len(nodes), size=2, replace=False)
        s, d = nodes[i], nodes[j]
        volume_gbps = float(volume_choices[int(rng.integers(0, len(volume_choices)))])
        total_requested_gbps += volume_gbps

        if (s, d) not in path_cache:
            path_cache[(s, d)] = k_shortest_paths(graph, s, d, k_paths)

        cands, meta = [], []
        for path in path_cache[(s, d)]:
            edges = path_edges(path)
            lens = path_link_lengths(graph, path)
            busy = np.zeros(n_wavelengths, dtype=bool)
            for e in edges:
                busy |= occ[e]
            free = np.flatnonzero(~busy)
            if free.size == 0:
                continue
            wl = int(free[0])
            gb_l, tr_l, co_l = _neighbor_state(occ_info, edges, wl, -1, n_wavelengths)
            gb_r, tr_r, co_r = _neighbor_state(occ_info, edges, wl, +1, n_wavelengths)

            for mod in allowed_mods:
                cands.append(
                    make_lightpath_features(
                        link_lens=lens,
                        constellation=mod,
                        volume_gbps=volume_gbps,
                        guardband_l=gb_l,
                        guardband_r=gb_r,
                        traffic_l=tr_l,
                        traffic_r=tr_r,
                        constellation_l=co_l,
                        constellation_r=co_r,
                    )
                )
                meta.append((edges, wl, mod))

        accepted = False
        if cands:
            feasible, scores = checker.check(cands)
            hits = np.flatnonzero(feasible)
            if hits.size:
                best_idx = int(hits[0])
                edges, wl, mod = meta[best_idx]
                for e in edges:
                    occ[e][wl] = True
                    occ_info[e][wl] = (volume_gbps, mod)
                seq += 1
                heapq.heappush(departures, (t + float(rng.exponential(1.0)), seq, edges, wl))
                accepted = True
                accepted_gbps += volume_gbps
                bits_list.append(math.log2(mod))
                margin_list.append(float(scores[best_idx]))

        if not accepted:
            blocked += 1

    return {
        "offered_load_erlang": float(offered_load_erlang),
        "blocking_probability": blocked / n_requests,
        "accepted_tbps": accepted_gbps / 1000.0,
        "throughput_ratio": accepted_gbps / max(1.0, total_requested_gbps),
        "avg_bits_per_symbol": float(np.mean(bits_list)) if bits_list else 0.0,
        "avg_predicted_margin_db": float(np.mean(margin_list)) if margin_list else 0.0,
    }
