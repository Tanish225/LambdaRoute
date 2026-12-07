import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from gui import build_topology_payload, make_handler, predict_path_qot
from model import QoTModel
from tests.test_model_and_rsa import _synthetic_fixture_df
from topology import build_topology


def test_gui_helpers_and_http_endpoints():
    graph = build_topology()
    model = QoTModel().fit(_synthetic_fixture_df(240), calibrate=True)
    topo = build_topology_payload(graph)
    assert len(topo["nodes"]) == 14
    assert len(topo["edges"]) == 22

    pred = predict_path_qot(graph, model, {"src": 1, "dst": 14, "constellation": 16})
    assert len(pred["paths"]) == 3
    assert len(pred["modulation_sweep"]) == 6
    assert pred["selected"]["order"] == 16

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(graph, model, topo))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "LambdaRoute" in html

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"src": 1, "dst": 14, "constellation": 4}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        api_pred = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert api_pred["selected"]["order"] == 4

        rsa_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/rsa",
            data=json.dumps({"mode": "risk_aware", "offered_load_erlang": 80, "n_requests": 80}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        api_rsa = json.loads(urllib.request.urlopen(rsa_req).read().decode("utf-8"))
        assert 0.0 <= api_rsa["blocking_probability"] <= 1.0
    finally:
        server.shutdown()
        server.server_close()
