"""
Lightweight interactive web GUI for LambdaRoute (Python stdlib HTTP server + JSON API).

Run:
  python gui.py
Then open http://127.0.0.1:8000 in your browser.
"""
import argparse
import json
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import networkx as nx

from dataset import load_balkancom2022, make_lightpath_features
from model import QoTModel
from physics import CONSTELLATIONS, constellation_name
from rsa import MLQoTChecker, k_shortest_paths, path_link_lengths, simulate_rsa
from topology import build_topology

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "qot_model.joblib"
)


def load_or_train_model(model_path: str = DEFAULT_MODEL_PATH) -> QoTModel:
    if os.path.exists(model_path):
        return QoTModel.load(model_path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    train_df, _ = load_balkancom2022("data/balkancom2022", max_train_files=1, max_test_files=1)
    model = QoTModel().fit(train_df)
    model.save(model_path)
    return model


def build_topology_payload(graph: nx.Graph) -> dict:
    pos = nx.spring_layout(graph, seed=42, weight=None)
    # Normalize coordinates into [60, 540] x [50, 310] for clean SVG rendering
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    nodes = []
    for n in sorted(graph.nodes):
        nx_norm = (pos[n][0] - x_min) / max(1e-9, x_max - x_min)
        ny_norm = (pos[n][1] - y_min) / max(1e-9, y_max - y_min)
        nodes.append(
            {
                "id": int(n),
                "x": round(60.0 + nx_norm * 480.0, 1),
                "y": round(50.0 + ny_norm * 260.0, 1),
            }
        )
    edges = [
        {"u": int(u), "v": int(v), "length_km": float(d["length_km"])}
        for u, v, d in sorted(graph.edges(data=True))
    ]
    return {"nodes": nodes, "edges": edges}


def predict_path_qot(graph: nx.Graph, model: QoTModel, params: dict) -> dict:
    src = int(params.get("src", 1))
    dst = int(params.get("dst", 14))
    if src == dst:
        raise ValueError("Source and destination nodes must be different.")
    if src not in graph or dst not in graph:
        raise ValueError(f"Nodes must be in {sorted(graph.nodes)}.")

    k_paths = k_shortest_paths(graph, src, dst, 3)
    path_idx = min(max(int(params.get("path_idx", 0)), 0), len(k_paths) - 1)
    selected_path = k_paths[path_idx]
    link_lens = path_link_lengths(graph, selected_path)

    constellation = int(params.get("constellation", 16))
    volume = float(params.get("volume_gbps", 200.0))
    gb_l = float(params.get("guardband_l", 25.0))
    gb_r = float(params.get("guardband_r", 25.0))
    tr_l = float(params.get("traffic_l", 200.0))
    tr_r = float(params.get("traffic_r", 200.0))
    co_l = int(params.get("constellation_l", 16))
    co_r = int(params.get("constellation_r", 16))

    sweep_orders = sorted(CONSTELLATIONS.keys())
    feat_rows = [
        make_lightpath_features(
            link_lens=link_lens,
            constellation=order,
            volume_gbps=volume,
            guardband_l=gb_l,
            guardband_r=gb_r,
            traffic_l=tr_l,
            traffic_r=tr_r,
            constellation_l=co_l,
            constellation_r=co_r,
        )
        for order in sweep_orders
    ]
    preds = model.predict_array(feat_rows)

    sweep = []
    selected_result = None
    for i, order in enumerate(sweep_orders):
        margin = float(preds["osnr_margin_db"][i])
        q10 = float(preds["osnr_q10_db"][i])
        q90 = float(preds["osnr_q90_db"][i])
        p_feas = float(preds["p_feasible"][i])
        entry = {
            "order": order,
            "name": constellation_name(order),
            "osnr_margin_db": round(margin, 3),
            "osnr_q10_db": round(q10, 3),
            "osnr_q90_db": round(q90, 3),
            "p_feasible": round(p_feas, 4),
            "point_feasible": margin >= 0.0,
            "risk_aware_feasible": q10 >= 0.0,
        }
        sweep.append(entry)
        if order == constellation:
            selected_result = entry

    paths_summary = [
        {
            "index": idx,
            "nodes": [int(n) for n in p],
            "link_lens": path_link_lengths(graph, p),
            "total_len_km": round(sum(path_link_lengths(graph, p)), 1),
        }
        for idx, p in enumerate(k_paths)
    ]

    return {
        "paths": paths_summary,
        "selected_path": paths_summary[path_idx],
        "selected": selected_result,
        "modulation_sweep": sweep,
    }


def make_handler(graph: nx.Graph, model: QoTModel, topo_payload: dict):
    class LambdaRouteHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: str, content_type: str):
            if not os.path.isfile(path):
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path).path
            if parsed in ("/", "/index.html"):
                return self._send_file(os.path.join(WEB_DIR, "index.html"), "text/html; charset=utf-8")
            if parsed == "/api/topology":
                return self._send_json(topo_payload)
            if parsed == "/api/summary":
                summary_path = os.path.join(RESULTS_DIR, "summary.json")
                if not os.path.exists(summary_path):
                    return self._send_json({"available": False})
                with open(summary_path, encoding="utf-8") as f:
                    return self._send_json({"available": True, "data": json.load(f)})
            if parsed.startswith("/results/") and parsed.endswith(".png"):
                safe_name = os.path.basename(parsed)
                return self._send_file(os.path.join(RESULTS_DIR, safe_name), "image/png")
            self.send_error(HTTPStatus.NOT_FOUND, "Route not found")

        def do_POST(self):
            parsed = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if parsed == "/api/predict":
                    return self._send_json(predict_path_qot(graph, model, body))
                if parsed == "/api/rsa":
                    mode = str(body.get("mode", "risk_aware"))
                    load_erlang = float(body.get("offered_load_erlang", 100.0))
                    n_requests = min(max(int(body.get("n_requests", 500)), 50), 3000)
                    n_wavelengths = min(max(int(body.get("n_wavelengths", 40)), 8), 80)
                    k_paths = min(max(int(body.get("k_paths", 3)), 1), 5)
                    res = simulate_rsa(
                        graph,
                        MLQoTChecker(model, mode=mode),
                        offered_load_erlang=load_erlang,
                        n_requests=n_requests,
                        k_paths=k_paths,
                        n_wavelengths=n_wavelengths,
                    )
                    res["mode"] = mode
                    return self._send_json(res)
                self.send_error(HTTPStatus.NOT_FOUND, "Route not found")
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return LambdaRouteHandler


def main():
    ap = argparse.ArgumentParser(description="Launch the LambdaRoute interactive web GUI.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = ap.parse_args()

    print("Loading topology and QoT model...")
    graph = build_topology()
    model = load_or_train_model(args.model)
    topo_payload = build_topology_payload(graph)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(graph, model, topo_payload))
    url = f"http://{args.host}:{args.port}"
    print(f"LambdaRoute GUI running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down LambdaRoute GUI.")
        server.server_close()


if __name__ == "__main__":
    main()
