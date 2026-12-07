import numpy as np
import pandas as pd

from dataset import FEATURES, make_lightpath_features
from model import QoTModel, evaluate
from rsa import MLQoTChecker, k_shortest_paths, simulate_rsa
from topology import build_topology


def _synthetic_fixture_df(n: int = 240) -> pd.DataFrame:
    """Small deterministic DataFrame fixture for fast unit-testing of model & RSA."""
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n):
        lens = rng.choice([80.0, 160.0, 240.0], size=int(rng.integers(1, 5))).tolist()
        const = int(rng.choice([2, 4, 8, 16, 32, 64]))
        vol = float(rng.choice([100.0, 200.0, 300.0]))
        gb_l = float(rng.choice([12.5, 25.0, 50.0]))
        gb_r = float(rng.choice([12.5, 25.0, 50.0]))
        feats = make_lightpath_features(lens, const, vol, gb_l, gb_r)
        # Smooth physics-shaped target only for unit-test interface verification
        margin = 14.0 - 0.01 * sum(lens) - 2.2 * np.log2(const) + float(rng.normal(0, 0.8))
        rows.append([*feats, margin, int(margin >= 0.0)])
    return pd.DataFrame(rows, columns=[*FEATURES, "osnr_margin_db", "feasible"])


def test_qot_model_fit_predict_and_save(tmp_path):
    df = _synthetic_fixture_df(240)
    train_df, test_df = df.iloc[:180], df.iloc[180:]
    model = QoTModel().fit(train_df, calibrate=True)

    pred = model.predict_array(test_df[FEATURES].values)
    assert pred["osnr_margin_db"].shape == (len(test_df),)
    assert np.all(pred["osnr_q10_db"] <= pred["osnr_margin_db"] + 1e-9)
    assert np.all(pred["osnr_q90_db"] >= pred["osnr_margin_db"] - 1e-9)

    metrics, _ = evaluate(model, test_df)
    assert metrics["osnr_r2"] > 0.7
    assert 0.0 <= metrics["clf_accuracy"] <= 1.0

    save_path = tmp_path / "qot.joblib"
    model.save(str(save_path))
    loaded = QoTModel.load(str(save_path))
    pred2 = loaded.predict_array(test_df[FEATURES].values)
    assert np.allclose(pred["osnr_margin_db"], pred2["osnr_margin_db"])


def test_rsa_simulation_and_risk_awareness():
    df = _synthetic_fixture_df(240)
    model = QoTModel().fit(df, calibrate=True)
    graph = build_topology()
    assert len(k_shortest_paths(graph, 1, 14, 3)) == 3

    low = simulate_rsa(graph, MLQoTChecker(model, mode="risk_aware"), offered_load_erlang=20, n_requests=150)
    high = simulate_rsa(graph, MLQoTChecker(model, mode="risk_aware"), offered_load_erlang=250, n_requests=150)
    assert high["blocking_probability"] >= low["blocking_probability"]

    mean_res = simulate_rsa(graph, MLQoTChecker(model, mode="mean"), offered_load_erlang=120, n_requests=150)
    safe_res = simulate_rsa(graph, MLQoTChecker(model, mode="risk_aware"), offered_load_erlang=120, n_requests=150)
    assert safe_res["blocking_probability"] >= mean_res["blocking_probability"] - 0.05
