"""
Real optical dataset loaders and physics-informed feature engineering.

Supports two peer-reviewed public datasets (zero synthetic generation):
  1. Politecnico di Milano BONSAI Lab (BalkanCom 2022): multi-hop WDM lightpaths
     with modulation, traffic, neighbor-channel interference, and residual OSNR margin.
  2. Scuola Superiore Sant'Anna ARNO Optical Testbed (JOCN): real hardware telemetry
     from Ericsson SPO 1400 coherent transponders and 4 EDFAs across 3x80 km spans.
"""
import ast
import glob
import math
import os

import numpy as np
import pandas as pd

from physics import q_from_ber

# Pre-deployment lightpath features (strictly excludes OSNR, system_margin, and IDs)
FEATURES = [
    "total_len_km",
    "n_hops",
    "min_link_km",
    "max_link_km",
    "mean_link_km",
    "n_spans",
    "constellation",
    "bits_per_symbol",
    "volume_gbps",
    "guardband_l",
    "guardband_r",
    "min_guardband",
    "inv_guardband_sum",
    "traffic_l",
    "traffic_r",
    "neighbor_traffic_sum",
    "constellation_l",
    "constellation_r",
]

ARNO_FEATURES = [
    "tx_osnr_db",
    "tx_log10_ber",
    "ampli1_in",
    "ampli1_out",
    "ampli1_gain",
    "ampli2_in",
    "ampli2_out",
    "ampli2_gain",
    "ampli3_in",
    "ampli3_out",
    "ampli3_gain",
    "ampli4_in",
    "ampli4_out",
    "ampli4_gain",
    "total_edfa_gain",
]


def make_lightpath_features(
    link_lens: list[float],
    constellation: int,
    volume_gbps: float,
    guardband_l: float = 25.0,
    guardband_r: float = 25.0,
    traffic_l: float = 200.0,
    traffic_r: float = 200.0,
    constellation_l: int = 16,
    constellation_r: int = 16,
    amplifier_spacing_km: float = 100.0,
) -> list[float]:
    """Build a single feature vector matching FEATURES for inference or RSA checks."""
    total_len = float(sum(link_lens))
    n_hops = float(len(link_lens))
    min_link = float(min(link_lens))
    max_link = float(max(link_lens))
    mean_link = total_len / max(1.0, n_hops)
    n_spans = float(sum(max(1, math.ceil(l_km / amplifier_spacing_km)) for l_km in link_lens))
    bits = math.log2(max(2, int(constellation)))
    gb_l = max(1.0, float(guardband_l))
    gb_r = max(1.0, float(guardband_r))
    return [
        total_len,
        n_hops,
        min_link,
        max_link,
        mean_link,
        n_spans,
        float(constellation),
        bits,
        float(volume_gbps),
        gb_l,
        gb_r,
        min(gb_l, gb_r),
        (1.0 / gb_l) + (1.0 / gb_r),
        float(traffic_l),
        float(traffic_r),
        float(traffic_l) + float(traffic_r),
        float(constellation_l),
        float(constellation_r),
    ]


def _to_float(series: pd.Series) -> pd.Series:
    """Convert numeric or European-decimal-comma strings (e.g. '37,5') to float."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype(str).str.replace(",", ".", regex=False).astype(float)


def engineer_balkancom_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw BalkanCom2022 lightpath CSV rows into clean ML features + targets."""
    link_lists = raw_df["link_len"].apply(
        lambda v: ast.literal_eval(v) if isinstance(v, str) else list(v)
    )
    amp_spacing = _to_float(raw_df["amplifier_spacing"])

    total_len = link_lists.apply(sum).astype(float)
    n_hops = link_lists.apply(len).astype(float)
    min_link = link_lists.apply(min).astype(float)
    max_link = link_lists.apply(max).astype(float)
    mean_link = total_len / n_hops.clip(lower=1.0)
    n_spans = pd.Series(
        [
            sum(max(1, math.ceil(l_km / sp)) for l_km in lens)
            for lens, sp in zip(link_lists, amp_spacing, strict=False)
        ],
        index=raw_df.index,
        dtype=float,
    )

    const = _to_float(raw_df["constellation"])
    gb_l = _to_float(raw_df["guardband_l"]).clip(lower=1.0)
    gb_r = _to_float(raw_df["guardband_r"]).clip(lower=1.0)
    tr_l = _to_float(raw_df["traffic_l"])
    tr_r = _to_float(raw_df["traffic_r"])
    osnr = _to_float(raw_df["OSNR"])

    out = pd.DataFrame(
        {
            "total_len_km": total_len,
            "n_hops": n_hops,
            "min_link_km": min_link,
            "max_link_km": max_link,
            "mean_link_km": mean_link,
            "n_spans": n_spans,
            "constellation": const,
            "bits_per_symbol": np.log2(const.clip(lower=2.0)),
            "volume_gbps": _to_float(raw_df["volume"]),
            "guardband_l": gb_l,
            "guardband_r": gb_r,
            "min_guardband": np.minimum(gb_l, gb_r),
            "inv_guardband_sum": (1.0 / gb_l) + (1.0 / gb_r),
            "traffic_l": tr_l,
            "traffic_r": tr_r,
            "neighbor_traffic_sum": tr_l + tr_r,
            "constellation_l": _to_float(raw_df["constellation_l"]),
            "constellation_r": _to_float(raw_df["constellation_r"]),
            "osnr_margin_db": osnr,
            "feasible": (osnr >= 0.0).astype(int),
        },
        index=raw_df.index,
    )
    if "hops_id" in raw_df.columns:
        out["hops_id"] = raw_df["hops_id"]
        out["link_len"] = raw_df["link_len"]
    return out


def _read_csv_folder(folder: str, max_files: int | None = None) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not paths:
        raise FileNotFoundError(
            f"No CSV files found in '{folder}'. Run `python scripts/download_data.py` first."
        )
    if max_files is not None:
        paths = paths[:max_files]
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def load_balkancom2022(
    data_dir: str = "data/balkancom2022",
    max_train_files: int | None = None,
    max_test_files: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load pre-split train and test lightpath datasets from data/balkancom2022/."""
    raw_train = _read_csv_folder(os.path.join(data_dir, "train"), max_files=max_train_files)
    raw_test = _read_csv_folder(os.path.join(data_dir, "test"), max_files=max_test_files)
    return engineer_balkancom_features(raw_train), engineer_balkancom_features(raw_test)


def pivot_arno_csv(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Align asynchronous device/amplifier rows by Timestamp into clean telemetry samples."""
    osnr = df.pivot_table(index="Timestamp", columns="ID", values="OSNR", aggfunc="first")
    ber = df.pivot_table(index="Timestamp", columns="ID", values="BER", aggfunc="first")
    pin = df.pivot_table(index="Timestamp", columns="ID", values="InputPower", aggfunc="first")
    pout = df.pivot_table(index="Timestamp", columns="ID", values="OutputPower", aggfunc="first")
    fail = df.groupby("Timestamp")["Failure"].max().fillna(0).astype(int)

    aligned = pd.concat(
        {
            "tx_osnr_db": osnr["SPO1/18/11"],
            "tx_ber": ber["SPO1/18/11"],
            "rx_osnr_db": osnr["SPO2/18/11"],
            "rx_ber": ber["SPO2/18/11"],
            "ampli1_in": pin["Ampli1"],
            "ampli1_out": pout["Ampli1"],
            "ampli2_in": pin["Ampli2"],
            "ampli2_out": pout["Ampli2"],
            "ampli3_in": pin["Ampli3"],
            "ampli3_out": pout["Ampli3"],
            "ampli4_in": pin["Ampli4"],
            "ampli4_out": pout["Ampli4"],
            "failure": fail,
        },
        axis=1,
    ).dropna()
    aligned["timestamp"] = aligned.index.astype(int)
    aligned["failure"] = aligned["failure"].astype(int)
    aligned["scenario"] = scenario

    # Keep valid strictly-positive BER measurements for log10(BER) and Q-factor
    aligned = aligned[(aligned["tx_ber"] > 0) & (aligned["rx_ber"] > 0)].copy()
    aligned["tx_log10_ber"] = np.log10(aligned["tx_ber"].clip(lower=1e-15))
    aligned["rx_log10_ber"] = np.log10(aligned["rx_ber"].clip(lower=1e-15))
    aligned["rx_q_db"] = aligned["rx_ber"].apply(q_from_ber)

    for idx in range(1, 5):
        aligned[f"ampli{idx}_gain"] = aligned[f"ampli{idx}_out"] - aligned[f"ampli{idx}_in"]
    aligned["total_edfa_gain"] = sum(aligned[f"ampli{i}_gain"] for i in range(1, 5))
    return aligned.sort_values("timestamp").reset_index(drop=True)


def load_arno_testbed(
    data_dir: str = "data/arno_testbed",
    train_frac: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load real ARNO optical testbed telemetry (SoftFailure + HardFailure).
    Splits each scenario chronologically (first `train_frac` train, rest test)
    to avoid temporal data leakage.
    """
    frames_train, frames_test = [], []
    for fname, scenario in [
        ("SoftFailure_dataset.csv", "soft_failure"),
        ("HardFailure_dataset.csv", "hard_failure"),
    ]:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing '{path}'. Run `python scripts/download_data.py` first."
            )
        aligned = pivot_arno_csv(pd.read_csv(path), scenario=scenario)
        cut = int(len(aligned) * train_frac)
        frames_train.append(aligned.iloc[:cut])
        frames_test.append(aligned.iloc[cut:])

    train_df = pd.concat(frames_train, ignore_index=True)
    test_df = pd.concat(frames_test, ignore_index=True)
    return train_df, test_df
