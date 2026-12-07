"""Publication-grade charts saved to results/."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, out: str, name: str):
    path = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"      saved {path}")


def qot_regression(test_df, pred, out: str):
    y = test_df["osnr_margin_db"].values
    yhat = pred["osnr_margin_db"]
    q10 = pred["osnr_q10_db"]
    q90 = pred["osnr_q90_db"]

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), size=min(2500, len(y)), replace=False)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    lo = min(y[idx].min(), yhat[idx].min())
    hi = max(y[idx].max(), yhat[idx].max())

    # Subsample error bars for readability
    err_idx = idx[:250]
    yerr = np.vstack([np.maximum(0, yhat[err_idx] - q10[err_idx]),
                      np.maximum(0, q90[err_idx] - yhat[err_idx])])
    ax[0].errorbar(y[err_idx], yhat[err_idx], yerr=yerr, fmt="none", ecolor="#95b3d7", alpha=0.45)
    ax[0].scatter(y[idx], yhat[idx], s=6, alpha=0.45, color="#1f4e79", label="Predicted mean")
    ax[0].plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Ideal (y = x)")
    ax[0].axhline(0.0, color="gray", ls=":", lw=0.9)
    ax[0].axvline(0.0, color="gray", ls=":", lw=0.9)
    ax[0].set_xlabel("Actual OSNR Margin (dB)")
    ax[0].set_ylabel("ML Predicted OSNR Margin (dB)")
    ax[0].set_title("BalkanCom 2022: Predicted vs. Actual OSNR Margin (80% PI)")
    ax[0].legend()
    ax[0].grid(alpha=0.25)

    residuals = yhat - y
    ax[1].hist(residuals, bins=60, color="#4f81bd", edgecolor="white", alpha=0.85)
    ax[1].axvline(0.0, color="r", ls="--", lw=1.2)
    ax[1].set_xlabel("Residual (Predicted - Actual), dB")
    ax[1].set_ylabel("Count")
    ax[1].set_title("OSNR Margin Residual Distribution")
    ax[1].grid(alpha=0.25)

    _save(fig, out, "qot_regression.png")


def confusion(cm, out: str):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(cm, cmap="Blues")
    thresh = cm.max() / 2.0
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i, f"{v:,}", ha="center", va="center", fontsize=13,
            color="white" if v > thresh else "black", fontweight="bold",
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Infeasible (<0 dB)", "Feasible (>=0 dB)"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Infeasible (<0 dB)", "Feasible (>=0 dB)"])
    ax.set_xlabel("ML Prediction")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Feasibility Confusion Matrix (BalkanCom 2022)")
    _save(fig, out, "confusion_matrix.png")


def baselines_and_importance(baselines: list[dict], importances: dict[str, float], out: str):
    fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.6))

    short_names = {
        "Linear (Ridge + Logistic)": "Linear\n(Ridge + Log)",
        "sklearn HistGradientBoosting": "sklearn\nHistGB",
    }
    names = [short_names.get(b["model"], b["model"]) for b in baselines]
    r2s = [b["osnr_r2"] for b in baselines]
    f1s = [b["clf_f1"] for b in baselines]
    x = np.arange(len(names))
    w = 0.35
    ax[0].bar(x - w / 2, r2s, width=w, label="OSNR Margin R²", color="#4f81bd")
    ax[0].bar(x + w / 2, f1s, width=w, label="Feasibility F1", color="#c0504d")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names)
    ax[0].set_ylim(0, 1.08)
    ax[0].set_ylabel("Score")
    ax[0].set_title("Model Benchmark on Held-Out Lightpaths")
    ax[0].legend()
    ax[0].grid(axis="y", alpha=0.25)

    top_items = list(importances.items())[:10][::-1]
    if top_items:
        feat_names = [k for k, _ in top_items]
        feat_vals = [v * 100.0 for _, v in top_items]
        ax[1].barh(feat_names, feat_vals, color="#2f6690")
        ax[1].set_xlabel("Relative Split Importance (%)")
        ax[1].set_title("Top Physical & Interference Features (LightGBM)")
        ax[1].grid(axis="x", alpha=0.25)

    _save(fig, out, "feature_importance.png")


def arno_hardware(test_df, preds: dict, out: str):
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.2), sharex=True)
    x = np.arange(len(test_df))

    ax[0].plot(x, test_df["rx_osnr_db"].values, label="Measured RX OSNR (dB)", lw=1.1, color="#1f4e79")
    ax[0].plot(x, preds["rx_osnr_pred"], label="ML Predicted RX OSNR (dB)", lw=1.0, ls="--", color="#e07a5f")
    ax[0].set_ylabel("RX OSNR (dB)")
    ax[0].set_title("ARNO Real Hardware Testbed: Time-Ordered Out-of-Sample Telemetry")
    ax[0].legend()
    ax[0].grid(alpha=0.25)

    ax[1].plot(x, test_df["rx_log10_ber"].values, label="Measured log10(BER)", lw=1.1, color="#2a9d8f")
    ax[1].plot(x, preds["rx_log10_ber_pred"], label="ML Predicted log10(BER)", lw=1.0, ls="--", color="#d62828")
    ax[1].set_xlabel("Chronological Test Sample Index (Soft + Hard Failure Runs)")
    ax[1].set_ylabel("log10(BER)")
    ax[1].legend()
    ax[1].grid(alpha=0.25)

    _save(fig, out, "arno_hardware_telemetry.png")


def rsa_curves(rsa_results: dict[str, list[dict]], out: str):
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
    styles = {
        "mean": ("Point-Estimate ML (q50)", "o-", "#c0504d"),
        "risk_aware": ("Risk-Aware ML (Conformal q10)", "s-", "#1f4e79"),
        "fixed_qpsk": ("Conservative QPSK/BPSK", "^--", "#4f772d"),
    }
    for mode, rows in rsa_results.items():
        label, fmt, color = styles[mode]
        loads = [r["offered_load_erlang"] for r in rows]
        pbs = [r["blocking_probability"] for r in rows]
        tbps = [r["accepted_tbps"] for r in rows]
        ax[0].plot(loads, pbs, fmt, color=color, label=label)
        ax[1].plot(loads, tbps, fmt, color=color, label=label)

    ax[0].set_xlabel("Offered Load (Erlangs)")
    ax[0].set_ylabel("Blocking Probability")
    ax[0].set_title("RSA Blocking Probability (14-Node Backbone, 40 Wavelengths)")
    ax[0].grid(alpha=0.25)
    ax[0].legend()

    ax[1].set_xlabel("Offered Load (Erlangs)")
    ax[1].set_ylabel("Accepted Traffic Volume (Tbps)")
    ax[1].set_title("Carried Network Capacity vs. Offered Load")
    ax[1].grid(alpha=0.25)
    ax[1].legend()

    _save(fig, out, "rsa_blocking_and_capacity.png")
