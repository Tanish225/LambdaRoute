import math

import pandas as pd

from dataset import FEATURES, engineer_balkancom_features, make_lightpath_features, pivot_arno_csv
from physics import Q_THRESHOLD_DB, ber_from_q, constellation_name, q_from_ber
from topology import build_topology


def test_threshold_is_about_9p8_db():
    assert abs(Q_THRESHOLD_DB - 9.8) < 0.1


def test_q_ber_roundtrip():
    for q_db in (6.0, 9.8, 12.5, 15.0):
        q_lin = 10 ** (q_db / 20.0)
        ber = ber_from_q(q_lin)
        assert math.isclose(q_from_ber(ber), q_db, abs_tol=1e-3)


def test_constellation_names():
    assert constellation_name(4) == "QPSK"
    assert constellation_name(16) == "16QAM"


def test_feature_vector_length_and_no_leakage():
    feats = make_lightpath_features([160.0, 240.0], constellation=16, volume_gbps=200.0)
    assert len(feats) == len(FEATURES)
    assert "system_margin" not in FEATURES
    assert "OSNR" not in FEATURES
    assert "osnr_margin_db" not in FEATURES


def test_engineer_balkancom_features_schema():
    sample = pd.DataFrame(
        [
            {
                "OSNR": 4.5,
                "instance": 1,
                "node_dst": 14,
                "node_src": 3,
                "amplifier_spacing": 100,
                "system_margin": 3.0,
                "fiber_loss": 0.2,
                "ampl_noise": 5,
                "constellation": 16,
                "volume": 200,
                "link_len": "(160, 240)",
                "hops_id": "(3, 5, 14)",
                "guardband_l": 12.5,
                "guardband_r": "37,5",
                "traffic_l": 300,
                "traffic_r": 150,
                "constellation_l": 16,
                "constellation_r": 4,
                "path_id": 0,
            }
        ]
    )
    out = engineer_balkancom_features(sample)
    assert list(out[FEATURES].columns) == FEATURES
    assert out["total_len_km"].iloc[0] == 400.0
    assert out["n_hops"].iloc[0] == 2.0
    assert out["n_spans"].iloc[0] == 5.0  # ceil(160/100)=2 + ceil(240/100)=3
    assert out["feasible"].iloc[0] == 1


def test_pivot_arno_csv_aligns_sensors():
    rows = []
    for ts, ber, osnr in [(100, 2e-7, 25.5), (104, 5e-4, 19.2)]:
        rows.append({"Timestamp": ts, "Type": "Devices", "ID": "SPO1/18/11", "BER": 2e-8, "OSNR": 38.0, "InputPower": None, "OutputPower": None, "Failure": None})
        rows.append({"Timestamp": ts, "Type": "Devices", "ID": "SPO2/18/11", "BER": ber, "OSNR": osnr, "InputPower": None, "OutputPower": None, "Failure": 1 if ts == 104 else None})
        for idx in range(1, 5):
            rows.append({"Timestamp": ts, "Type": "Infrastructure", "ID": f"Ampli{idx}", "BER": None, "OSNR": None, "InputPower": -18.0, "OutputPower": 0.5, "Failure": None})
    df = pivot_arno_csv(pd.DataFrame(rows), scenario="test")
    assert len(df) == 2
    assert math.isclose(df["total_edfa_gain"].iloc[0], 4 * 18.5, abs_tol=1e-6)
    assert df["failure"].tolist() == [0, 1]


def test_backbone_topology_structure():
    g = build_topology()
    assert g.number_of_nodes() == 14
    assert g.number_of_edges() == 22
    assert all(d["length_km"] > 0 for _, _, d in g.edges(data=True))
