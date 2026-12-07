"""
Probabilistic ML QoT estimators and baseline benchmarking.

Uses LightGBM (with quantile regression + split-conformal lower-bound calibration
for risk-aware optical provisioning), falling back to scikit-learn's
HistGradientBoosting if LightGBM is unavailable.
"""
import math

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import ARNO_FEATURES, FEATURES

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    BACKEND = "LightGBM"

    def _mean_reg():
        return LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            verbose=-1,
            random_state=42,
        )

    def _quant_reg(alpha: float):
        return LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            verbose=-1,
            random_state=42,
        )

    def _clf():
        return LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            verbose=-1,
            random_state=42,
        )

except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    BACKEND = "scikit-learn HistGradientBoosting (LightGBM not installed)"

    def _mean_reg():
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42)

    def _quant_reg(alpha: float):
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=alpha, max_iter=350, learning_rate=0.05, random_state=42
        )

    def _clf():
        return HistGradientBoostingClassifier(max_iter=350, learning_rate=0.05, random_state=42)


class QoTModel:
    """
    Probabilistic QoT estimator for unestablished WDM lightpaths.

    Predicts:
      - `osnr_margin_db`: expected residual OSNR margin (dB)
      - `osnr_q10_db`: calibrated 10th-percentile lower bound (risk-aware admission)
      - `osnr_q90_db`: 90th-percentile upper bound
      - `p_feasible`: probability that OSNR margin >= 0 dB
    """

    def __init__(self):
        self.mean_reg = _mean_reg()
        self.q10_reg = _quant_reg(0.10)
        self.q90_reg = _quant_reg(0.90)
        self.clf = _clf()
        self.conformal_lower_offset = 0.0

    def fit(self, df, calibrate: bool = True):
        if calibrate and len(df) >= 200:
            fit_df, cal_df = train_test_split(
                df, test_size=0.15, random_state=42, stratify=df["feasible"]
            )
        else:
            fit_df, cal_df = df, None

        X = fit_df[FEATURES].values
        y = fit_df["osnr_margin_db"].values
        y_f = fit_df["feasible"].astype(int).values

        self.mean_reg.fit(X, y)
        self.q10_reg.fit(X, y)
        self.q90_reg.fit(X, y)
        self.clf.fit(X, y_f)

        # One-sided split-conformal calibration on held-out calibration slice
        if cal_df is not None:
            cal_q10 = self.q10_reg.predict(cal_df[FEATURES].values)
            nonconformity = cal_q10 - cal_df["osnr_margin_db"].values
            # 90th percentile of (q10 - y) ensures y >= q10 - offset with >= 90% probability
            self.conformal_lower_offset = float(np.quantile(nonconformity, 0.90))
        else:
            self.conformal_lower_offset = 0.0
        return self

    def predict_array(self, X) -> dict:
        X = np.asarray(X, dtype=float)
        mean = self.mean_reg.predict(X)
        q10_raw = self.q10_reg.predict(X)
        q90 = self.q90_reg.predict(X)
        q10_cal = np.minimum(q10_raw - self.conformal_lower_offset, mean)
        q90 = np.maximum(q90, mean)
        return {
            "osnr_margin_db": mean,
            "osnr_q10_db": q10_cal,
            "osnr_q90_db": q90,
            "p_feasible": self.clf.predict_proba(X)[:, 1],
        }

    def feature_importances(self) -> dict[str, float]:
        if hasattr(self.mean_reg, "feature_importances_"):
            raw = np.asarray(self.mean_reg.feature_importances_, dtype=float)
            total = raw.sum() or 1.0
            pairs = sorted(zip(FEATURES, raw / total, strict=False), key=lambda kv: kv[1], reverse=True)
            return {k: float(v) for k, v in pairs}
        return {}

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "QoTModel":
        return joblib.load(path)


def evaluate(model: QoTModel, df) -> tuple[dict, dict]:
    """Compute regression, probabilistic interval, and classification metrics on test data."""
    pred = model.predict_array(df[FEATURES].values)
    y = df["osnr_margin_db"].values
    y_f = df["feasible"].astype(int).values
    y_hat = (pred["p_feasible"] >= 0.5).astype(int)

    # Empirical coverage of [q10, q90] and one-sided safety guarantee y >= q10
    lower_safety = float((y >= pred["osnr_q10_db"]).mean())
    interval_cov = float(((y >= pred["osnr_q10_db"]) & (y <= pred["osnr_q90_db"])).mean())
    mean_width = float((pred["osnr_q90_db"] - pred["osnr_q10_db"]).mean())

    # Risk-aware violation rate if admitting when predicted margin >= 0
    admit_mean = pred["osnr_margin_db"] >= 0.0
    admit_safe = pred["osnr_q10_db"] >= 0.0
    viol_mean = float(((y < 0.0) & admit_mean).sum() / max(1, admit_mean.sum()))
    viol_safe = float(((y < 0.0) & admit_safe).sum() / max(1, admit_safe.sum()))

    metrics = {
        "backend": BACKEND,
        "osnr_r2": float(r2_score(y, pred["osnr_margin_db"])),
        "osnr_rmse_db": float(math.sqrt(mean_squared_error(y, pred["osnr_margin_db"]))),
        "osnr_mae_db": float(mean_absolute_error(y, pred["osnr_margin_db"])),
        "q10_safety_coverage": lower_safety,
        "interval_80_coverage": interval_cov,
        "interval_mean_width_db": mean_width,
        "point_admit_violation_rate": viol_mean,
        "safe_admit_violation_rate": viol_safe,
        "clf_accuracy": float(accuracy_score(y_f, y_hat)),
        "clf_precision": float(precision_score(y_f, y_hat, zero_division=0)),
        "clf_recall": float(recall_score(y_f, y_hat, zero_division=0)),
        "clf_f1": float(f1_score(y_f, y_hat, zero_division=0)),
        "clf_roc_auc": float(roc_auc_score(y_f, pred["p_feasible"])),
        "confusion_matrix": confusion_matrix(y_f, y_hat, labels=[0, 1]).tolist(),
    }
    return metrics, pred


def compare_baselines(train_df, test_df) -> list[dict]:
    """Compare linear Ridge/Logistic baseline vs HistGradientBoosting vs LightGBM."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    X_tr, y_tr, f_tr = (
        train_df[FEATURES].values,
        train_df["osnr_margin_db"].values,
        train_df["feasible"].astype(int).values,
    )
    X_te, y_te, f_te = (
        test_df[FEATURES].values,
        test_df["osnr_margin_db"].values,
        test_df["feasible"].astype(int).values,
    )

    candidates = [
        (
            "Linear (Ridge + Logistic)",
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        ),
        (
            "sklearn HistGradientBoosting",
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42),
            HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42),
        ),
        (
            BACKEND,
            _mean_reg(),
            _clf(),
        ),
    ]

    results = []
    for name, reg, clf in candidates:
        reg.fit(X_tr, y_tr)
        clf.fit(X_tr, f_tr)
        y_pred = reg.predict(X_te)
        f_prob = clf.predict_proba(X_te)[:, 1]
        f_pred = (f_prob >= 0.5).astype(int)
        results.append(
            {
                "model": name,
                "osnr_r2": float(r2_score(y_te, y_pred)),
                "osnr_rmse_db": float(math.sqrt(mean_squared_error(y_te, y_pred))),
                "clf_accuracy": float(accuracy_score(f_te, f_pred)),
                "clf_f1": float(f1_score(f_te, f_pred, zero_division=0)),
            }
        )
    return results


class HardwareQoTModel:
    """Real-hardware QoT & failure detector trained on ARNO optical testbed telemetry."""

    def __init__(self):
        self.osnr_reg = _mean_reg()
        self.ber_reg = _mean_reg()
        self.fail_clf = _clf()

    def fit(self, train_df):
        X = train_df[ARNO_FEATURES].values
        self.osnr_reg.fit(X, train_df["rx_osnr_db"].values)
        self.ber_reg.fit(X, train_df["rx_log10_ber"].values)
        self.fail_clf.fit(X, train_df["failure"].astype(int).values)
        return self

    def evaluate(self, test_df) -> tuple[dict, dict]:
        X = test_df[ARNO_FEATURES].values
        osnr_pred = self.osnr_reg.predict(X)
        ber_pred = self.ber_reg.predict(X)
        fail_prob = self.fail_clf.predict_proba(X)[:, 1]
        fail_hat = (fail_prob >= 0.5).astype(int)
        fail_true = test_df["failure"].astype(int).values

        metrics = {
            "train_samples": None,  # filled by caller
            "test_samples": len(test_df),
            "rx_osnr_r2": float(r2_score(test_df["rx_osnr_db"].values, osnr_pred)),
            "rx_osnr_rmse_db": float(
                math.sqrt(mean_squared_error(test_df["rx_osnr_db"].values, osnr_pred))
            ),
            "rx_log10_ber_r2": float(r2_score(test_df["rx_log10_ber"].values, ber_pred)),
            "rx_log10_ber_rmse": float(
                math.sqrt(mean_squared_error(test_df["rx_log10_ber"].values, ber_pred))
            ),
            "failure_accuracy": float(accuracy_score(fail_true, fail_hat)),
            "failure_f1": float(f1_score(fail_true, fail_hat, zero_division=0)),
        }
        preds = {
            "rx_osnr_pred": osnr_pred,
            "rx_log10_ber_pred": ber_pred,
            "failure_prob": fail_prob,
        }
        return metrics, preds
