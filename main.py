"""
LambdaRoute end-to-end pipeline on real public optical datasets:
  1. Load Polimi BalkanCom 2022 WDM lightpaths (data/balkancom2022/)
  2. Train probabilistic LightGBM QoT estimator (mean + conformal lower/upper quantiles + classifier)
  3. Benchmark against linear and HistGradientBoosting baselines + feature importances
  4. Validate on real ARNO hardware testbed telemetry (data/arno_testbed/)
  5. Simulate QoT-aware dynamic RSA on the extracted 14-node, 22-link backbone
"""
import argparse
import json
import os

import plots
from benchmark import run_benchmark
from dataset import load_arno_testbed, load_balkancom2022
from model import BACKEND, HardwareQoTModel, QoTModel, compare_baselines, evaluate
from rsa import MLQoTChecker, simulate_rsa
from topology import build_topology


def main():
    ap = argparse.ArgumentParser(description="LambdaRoute: ML QoT estimation + QoT-aware WDM RSA")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="Faster run using 1 train/test shard")
    ap.add_argument("--skip-arno", action="store_true", help="Skip ARNO hardware telemetry track")
    ap.add_argument("--skip-rsa", action="store_true", help="Skip dynamic RSA simulation")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    max_files = 1 if args.quick else None
    print("[1/5] Loading BalkanCom 2022 WDM lightpath dataset...")
    train_df, test_df = load_balkancom2022(
        os.path.join(args.data_dir, "balkancom2022"),
        max_train_files=max_files,
        max_test_files=max_files,
    )
    print(
        f"      train={len(train_df):,}  test={len(test_df):,}  "
        f"feasible(test)={test_df['feasible'].mean():.1%}"
    )

    print(f"[2/5] Training probabilistic QoT model ({BACKEND})...")
    model = QoTModel().fit(train_df)
    model.save("models/qot_model.joblib")
    print(f"      conformal q10 safety offset = {model.conformal_lower_offset:+.3f} dB")

    print("[3/5] Evaluating on held-out test set & comparing baselines...")
    metrics, pred = evaluate(model, test_df)
    baselines = compare_baselines(train_df, test_df)
    importances = model.feature_importances()
    print(
        f"      OSNR margin R² = {metrics['osnr_r2']:.4f}   "
        f"RMSE = {metrics['osnr_rmse_db']:.3f} dB   "
        f"MAE = {metrics['osnr_mae_db']:.3f} dB"
    )
    print(
        f"      80% PI coverage = {metrics['interval_80_coverage']:.3f}   "
        f"q10 safety coverage = {metrics['q10_safety_coverage']:.3f}"
    )
    print(
        f"      Violation rate: point={metrics['point_admit_violation_rate']:.3f}  ->  "
        f"risk-aware q10={metrics['safe_admit_violation_rate']:.3f}"
    )
    print(
        f"      Feasibility acc = {metrics['clf_accuracy']:.4f}   "
        f"F1 = {metrics['clf_f1']:.4f}   AUC = {metrics['clf_roc_auc']:.4f}"
    )
    plots.qot_regression(test_df, pred, args.out)
    plots.confusion(metrics["confusion_matrix"], args.out)
    plots.baselines_and_importance(baselines, importances, args.out)

    bench = run_benchmark(model, test_df, n=200 if args.quick else 500)
    print(
        f"      inference latency: single={bench['ml_single_ms']:.3f} ms   "
        f"batch={bench['ml_batch_per_lightpath_ms']:.4f} ms/lightpath"
    )

    arno_metrics = None
    if not args.skip_arno:
        print("[4/5] Validating on real ARNO optical hardware testbed telemetry...")
        arno_tr, arno_te = load_arno_testbed(os.path.join(args.data_dir, "arno_testbed"))
        hw_model = HardwareQoTModel().fit(arno_tr)
        arno_metrics, arno_preds = hw_model.evaluate(arno_te)
        arno_metrics["train_samples"] = len(arno_tr)
        print(
            f"      train={len(arno_tr):,}  test={len(arno_te):,}  "
            f"RX OSNR R²={arno_metrics['rx_osnr_r2']:.4f} (RMSE={arno_metrics['rx_osnr_rmse_db']:.3f} dB)  "
            f"Failure F1={arno_metrics['failure_f1']:.4f}"
        )
        plots.arno_hardware(arno_te, arno_preds, args.out)
    else:
        print("[4/5] Skipping ARNO testbed validation (--skip-arno).")

    rsa_results = {}
    if not args.skip_rsa:
        print("[5/5] Running dynamic QoT-aware RSA on extracted 14-node backbone...")
        graph = build_topology(train_df)
        loads = [40, 100, 160] if args.quick else [40, 70, 100, 130, 160, 200]
        n_req = 600 if args.quick else 2000
        for mode in ("mean", "risk_aware", "fixed_qpsk"):
            checker = MLQoTChecker(model, mode=mode)
            rows = [simulate_rsa(graph, checker, load, n_requests=n_req) for load in loads]
            rsa_results[mode] = rows
            summary_str = ", ".join(
                f"{r['offered_load_erlang']:.0f}E: Pb={r['blocking_probability']:.3f} "
                f"({r['accepted_tbps']:.1f} Tbps)"
                for r in rows
            )
            print(f"      {mode:11s} -> {summary_str}")
        plots.rsa_curves(rsa_results, args.out)
    else:
        print("[5/5] Skipping RSA simulation (--skip-rsa).")

    summary = {
        "backend": BACKEND,
        "dataset": {
            "balkancom2022_train_samples": len(train_df),
            "balkancom2022_test_samples": len(test_df),
            "topology_nodes": 14,
            "topology_links": 22,
        },
        "metrics": metrics,
        "baselines": baselines,
        "feature_importances": importances,
        "latency_benchmark": bench,
        "arno_hardware_metrics": arno_metrics,
        "rsa": rsa_results,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. Results and charts written to ./{args.out}/")


if __name__ == "__main__":
    main()
