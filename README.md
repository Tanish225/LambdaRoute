# LambdaRoute

**Probabilistic ML Quality-of-Transmission (QoT) Estimation & Risk-Aware Routing and Spectrum Assignment (RSA) for WDM Optical Networks**

[![CI](https://github.com/Tanish225/LambdaRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanish225/LambdaRoute/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

LambdaRoute replaces simplified toy optical formulas with **real, peer-reviewed optical networking datasets**, **conformal quantile LightGBM models**, **hardware testbed telemetry validation**, and a **dynamic spectrum-aware WDM RSA simulator** on a 14-node, 22-link backbone.

---

## Where the Data & Models Come From

LambdaRoute uses **zero synthetic toy dataset generation**. Every model is trained and evaluated on two published optical datasets stored in `data/` (and reproducible via `scripts/download_data.py`):

1. **Multi-Hop WDM Mesh QoT Dataset (`data/balkancom2022/`)**
   * **Source:** Politecnico di Milano BONSAI Lab — [*Calibrated Probabilistic QoT Regression for Unestablished Lightpaths in Optical Networks* (BalkanCom 2022)](https://github.com/bonsai-lab-polimi/balkancom2022-qot-regression).
   * **Scale:** **54,000 training** lightpaths (`train_1..3.csv`) and **54,000 held-out test** lightpaths (`test_1..3.csv`) across a **14-node, 22-link** optical backbone extracted directly from `hops_id` and `link_len`.
   * **Features (strictly pre-deployment, zero leakage):** path length, hop count, min/max/mean link lengths, span count, modulation order (`BPSK` to `64QAM`), requested traffic (`50–500 Gbps`), and left/right adjacent-channel guardbands, traffic, and constellations (`system_margin`, `OSNR`, and path IDs are excluded from inputs).
   * **Target:** Residual OSNR margin in dB (`OSNR >= 0 dB` is feasible).

2. **Real Optical Hardware Testbed Telemetry (`data/arno_testbed/`)**
   * **Source:** Scuola Superiore Sant'Anna InRete Lab — [ARNO Optical Failure Dataset](https://github.com/Network-And-Services/optical-failure-dataset) (Ericsson SPO 1400 100G coherent transponders + 4 EDFAs across 3 × 80 km fiber spans).
   * **Scale:** **14,723** timestamp-aligned hardware measurements (`10,305` train / `4,418` chronological test across soft- and hard-failure runs).
   * **Task:** Predict receiver `RX OSNR (dB)`, `log10(BER)`, and optical failure flags strictly out-of-time from TX telemetry and per-EDFA input/output power & gain.

---

## ML Architecture & Risk-Aware RSA

In optical transport networks, predicting only the **expected** OSNR margin (`q50`) causes costly **QoT outage violations** whenever unmodeled channel/system margins fluctuate below `0 dB`. LambdaRoute trains four **LightGBM** predictors in `model.py`:

* `mean_reg`: expected residual OSNR margin (dB)
* `q10_reg` & `q90_reg`: 10th and 90th percentile quantile regressors (80% prediction interval)
* **Split-Conformal Calibration:** adjusts `q10` on a held-out calibration slice (`+0.269 dB` offset) so `OSNR >= q10_calibrated` holds with **≥ 90% empirical coverage**
* `clf`: calibrated feasibility classifier $P(\text{margin} \ge 0\text{ dB})$

In `rsa.py`, dynamic Poisson connection requests on the 14-node backbone evaluate $K=3$ shortest paths and adaptive modulation (`64QAM → 32QAM → 16QAM → 8QAM → QPSK → BPSK`) using First-Fit wavelength continuity and live adjacent-channel interference checks (`guardband_l/r`, `traffic_l/r`, `constellation_l/r`).

---

## Key Results (Held-Out Test Sets)

### 1. BalkanCom 2022 QoT Estimation (`54,000` test lightpaths)

| Metric | Value | Notes |
| --- | --- | --- |
| **OSNR Margin $R^2$ / MAE** | `0.6861` / `2.830 dB` | Aleatoric spread comes from unmeasured `system_margin` |
| **Conformal `q10` Safety Coverage** | **`90.2%`** | Matches 90% target on unseen test lightpaths |
| **80% Prediction Interval Coverage** | `77.5%` | Mean interval width `8.62 dB` |
| **Point-Estimate Violation Rate (`mean`)** | `9.3%` | False-feasible rate when admitting on `mean >= 0` |
| **Risk-Aware Violation Rate (`q10`)** | **`2.7%`** | **3.4× fewer QoT outages** via conformal `q10` |
| **Feasibility Accuracy / F1 / ROC-AUC** | `86.2%` / `0.919` / `0.880` | `LGBMClassifier` |
| **Inference Latency (single / batch)** | `1.23 ms` / **`0.025 ms`** | Sub-25 µs per lightpath when batched |

<p align="center">
  <img src="results/qot_regression.png" alt="OSNR Margin Regression and Residuals" width="90%"/>
</p>

<p align="center">
  <img src="results/confusion_matrix.png" alt="Feasibility Confusion Matrix" width="46%"/>
  <img src="results/feature_importance.png" alt="Model Benchmark and Feature Importances" width="52%"/>
</p>

### 2. Real ARNO Hardware Testbed Validation (`4,418` chronological test samples)

* **Failure Detection Accuracy / F1:** **`95.5%`** / `0.787`
* **RX OSNR RMSE:** `3.78 dB` (`R² = 0.325` including total signal-loss hard-failure drops to 0 dB)
* **RX $\log_{10}(\text{BER})$ RMSE:** `1.24` (`R² = 0.452`)

<p align="center">
  <img src="results/arno_hardware_telemetry.png" alt="ARNO Real Hardware Telemetry Predictions" width="90%"/>
</p>

### 3. Dynamic RSA on the 14-Node, 22-Link Backbone (40 Wavelengths)

* **Point-Estimate ML (`mean`):** `0.0% → 5.1%` blocking (`40 → 200 Erlangs`), `5.55 bits/symbol`, but carries a `9.3%` QoT violation risk.
* **Risk-Aware ML (`q10`):** **`2.5% → 8.9%`** blocking, **`4.57 bits/symbol`** (**2.35× higher spectral efficiency** than fixed QPSK/BPSK's `1.94 bits/symbol`), while holding violations to **`2.7%`**.

<p align="center">
  <img src="results/rsa_blocking_and_capacity.png" alt="RSA Blocking Probability and Carried Capacity" width="90%"/>
</p>

---

## Project Layout

```text
LambdaRoute/
├── data/
│   ├── balkancom2022/      # Polimi BalkanCom 2022 train/test WDM lightpath CSVs
│   └── arno_testbed/       # Sant'Anna ARNO real hardware testbed telemetry CSVs
├── scripts/
│   └── download_data.py    # Reproducible downloader for both public datasets
├── tests/                  # Pytest unit & integration suite
├── dataset.py              # Zero-leakage feature engineering & ARNO timestamp alignment
├── topology.py             # 14-node, 22-link backbone extracted from BalkanCom 2022
├── physics.py              # Optical Q-factor <-> BER conversions & constellation standards
├── model.py                # Probabilistic LightGBM (mean, q10/q90 conformal, clf) + ARNO model
├── rsa.py                  # K-shortest-path, First-Fit, neighbor-aware dynamic WDM RSA
├── benchmark.py            # Single vs. batched ML inference latency benchmark
├── plots.py                # Chart generation into results/
├── main.py                 # End-to-end training, evaluation, hardware validation & RSA pipeline
├── gui.py                  # Lightweight interactive web UI (zero extra dependencies)
├── web/index.html          # Single-page topology, QoT explorer & RSA dashboard
├── check_lightpath.py      # CLI for single multi-hop lightpath QoT checks
├── Makefile                # Setup, download, train, test, lint shortcuts
└── pyproject.toml          # Ruff & pytest configuration
```

---

## Quickstart

### 1. Setup Environment

On Apple Silicon macOS, install OpenMP (`brew install libomp`) for LightGBM, then create a virtual environment:

```bash
git clone https://github.com/Tanish225/LambdaRoute.git
cd LambdaRoute
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Interactive Web GUI (`python gui.py`)

LambdaRoute includes a zero-extra-dependency web dashboard (`gui.py` + `web/index.html`, built on Python's standard `http.server`):

* **Lightpath QoT Explorer:** Click any two nodes on the interactive **14-node, 22-link SVG backbone** to pick Source/Destination, compare $K=3$ shortest paths, tune modulation (`BPSK`–`64QAM`), traffic (`50–500 Gbps`), and adjacent-channel guardbands/interference, and view live expected OSNR margin, 80% conformal CI (`[q10, q90]`), $P(\text{feasible})$, and a **Modulation Sweep** chart across all 6 modulation orders.
* **Dynamic RSA Simulator:** Run live discrete-event WDM RSA simulations across offered loads (Erlangs), wavelengths, and admission modes (`risk_aware`, `mean`, `fixed_qpsk`) or compare all three side by side.
* **Benchmarks & Charts:** Inspect held-out BalkanCom 2022 + ARNO testbed KPIs and all generated evaluation charts.

### 3. Run Tests, Pipeline, and Lightpath CLI

```bash
# Re-download datasets if needed (already included in data/)
python scripts/download_data.py

# Run unit tests & linter
pytest -v
ruff check .

# Full pipeline (54k train/test + ARNO testbed + 6-load RSA)
python main.py
# Or fast sanity run (~15s):
python main.py --quick

# Inspect a single 3-hop 16QAM lightpath
python check_lightpath.py --links 160 240 160 --constellation 16 --volume 200

# Launch the interactive web GUI (opens http://127.0.0.1:8000)
python gui.py
```

---

## References & Dataset Attribution

* N. Di Cicco, M. Ibrahimi, C. Rottondi, and M. Tornatore (Politecnico di Milano, BONSAI Lab), *"Calibrated Probabilistic QoT Regression for Unestablished Lightpaths in Optical Networks"*, IEEE BalkanCom 2022 (`bonsai-lab-polimi/balkancom2022-qot-regression`).
* A. Sgambelluri et al. (Scuola Superiore Sant'Anna), *"Reliable and scalable Kafka-based framework for optical network telemetry"*, JOCN 2021 (`optical-failure-dataset`).
