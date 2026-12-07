"""
Check a single multi-hop WDM lightpath using the trained LambdaRoute QoT model.

Example:
  python check_lightpath.py --links 160 240 160 --constellation 16 --volume 200
"""
import argparse
import os

from dataset import make_lightpath_features
from model import QoTModel
from physics import constellation_name


def main():
    ap = argparse.ArgumentParser(description="Predict OSNR margin and feasibility for a lightpath.")
    ap.add_argument(
        "--links", type=float, nargs="+", required=True,
        help="Hop-by-hop link lengths in km (e.g. --links 160 240 160)",
    )
    ap.add_argument("--constellation", type=int, choices=[2, 4, 8, 16, 32, 64], default=16)
    ap.add_argument("--volume", type=float, default=200.0, help="Requested bit rate in Gbps")
    ap.add_argument("--guardband-l", type=float, default=25.0, help="Left guardband in GHz")
    ap.add_argument("--guardband-r", type=float, default=25.0, help="Right guardband in GHz")
    ap.add_argument("--traffic-l", type=float, default=200.0, help="Left neighbor traffic in Gbps")
    ap.add_argument("--traffic-r", type=float, default=200.0, help="Right neighbor traffic in Gbps")
    ap.add_argument("--const-l", type=int, default=16, help="Left neighbor constellation order")
    ap.add_argument("--const-r", type=int, default=16, help="Right neighbor constellation order")
    ap.add_argument("--model", default="models/qot_model.joblib")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model not found at '{args.model}'. Run `python main.py` first.")

    model = QoTModel.load(args.model)
    feats = make_lightpath_features(
        link_lens=args.links,
        constellation=args.constellation,
        volume_gbps=args.volume,
        guardband_l=args.guardband_l,
        guardband_r=args.guardband_r,
        traffic_l=args.traffic_l,
        traffic_r=args.traffic_r,
        constellation_l=args.const_l,
        constellation_r=args.const_r,
    )
    pred = model.predict_array([feats])
    margin = float(pred["osnr_margin_db"][0])
    q10 = float(pred["osnr_q10_db"][0])
    q90 = float(pred["osnr_q90_db"][0])
    p_feas = float(pred["p_feasible"][0])

    print("\n=== LambdaRoute QoT Prediction ===")
    print(f"  Path               : {len(args.links)} hops, {sum(args.links):.1f} km ({args.links})")
    print(f"  Modulation / Rate  : {constellation_name(args.constellation)} @ {args.volume:.0f} Gbps")
    print(f"  Expected OSNR marg : {margin:+.2f} dB")
    print(f"  80% Conf. Interval : [{q10:+.2f}, {q90:+.2f}] dB")
    print(f"  P(feasible >= 0dB) : {p_feas:.3f}")
    print(f"  Point Verdict      : {'FEASIBLE' if margin >= 0.0 else 'INFEASIBLE'}")
    print(f"  Risk-Aware (q10)   : {'FEASIBLE' if q10 >= 0.0 else 'INFEASIBLE'}")


if __name__ == "__main__":
    main()
