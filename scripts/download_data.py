"""Download real, peer-reviewed public optical QoT and telemetry datasets into data/."""
import argparse
import os
import urllib.request

DATASETS = {
    "balkancom2022": {
        "description": (
            "Politecnico di Milano BONSAI Lab QoT Regression Dataset (BalkanCom 2022): "
            "multi-hop WDM lightpaths with constellation, traffic, neighbor-channel interference, "
            "and residual OSNR margin."
        ),
        "base_url": "https://raw.githubusercontent.com/bonsai-lab-polimi/balkancom2022-qot-regression/main/datasets",
        "files": {
            "train/train_1.csv": "train/train_1.csv",
            "train/train_2.csv": "train/train_2.csv",
            "train/train_3.csv": "train/train_3.csv",
            "test/test_1.csv": "test/test_1.csv",
            "test/test_2.csv": "test/test_2.csv",
            "test/test_3.csv": "test/test_3.csv",
        },
    },
    "arno_testbed": {
        "description": (
            "Scuola Superiore Sant'Anna ARNO Optical Testbed Dataset: real hardware measurements "
            "from Ericsson SPO 1400 coherent transponders and 4 EDFAs over 3x80 km fiber spans."
        ),
        "base_url": "https://raw.githubusercontent.com/Network-And-Services/optical-failure-dataset/main",
        "files": {
            "SoftFailure_dataset.csv": "SoftFailure_dataset.csv",
            "HardFailure_dataset.csv": "HardFailure_dataset.csv",
        },
    },
}


def download_file(url: str, dest: str, force: bool = False) -> bool:
    if os.path.exists(dest) and not force:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "LambdaRoute/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    return True


def download_all(data_dir: str = "data", names=None, force: bool = False):
    targets = names or list(DATASETS.keys())
    for name in targets:
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASETS)}")
        spec = DATASETS[name]
        print(f"[download] {name}: {spec['description']}")
        for rel_remote, rel_local in spec["files"].items():
            url = f"{spec['base_url']}/{rel_remote}"
            dest = os.path.join(data_dir, name, rel_local)
            fetched = download_file(url, dest, force=force)
            status = "downloaded" if fetched else "cached"
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"           {status:10s} {dest} ({size_mb:.2f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Download public optical QoT datasets.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dataset", action="append", choices=list(DATASETS.keys()),
                    help="Specific dataset(s) to download (default: all).")
    ap.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = ap.parse_args()
    download_all(args.data_dir, args.dataset, force=args.force)


if __name__ == "__main__":
    main()
