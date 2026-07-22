import argparse
import os
import shutil

import kagglehub

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")


def download_paysim(force: bool = False) -> str:
    csv_path = os.path.join(RAW_DIR, "PS_20174392719_1491204439457_log.csv")

    if os.path.exists(csv_path) and not force:
        print(f"File already exists at {csv_path} (use --force to re-download)")
        return csv_path

    if os.path.exists(csv_path):
        os.remove(csv_path)

    print("Downloading PaySim dataset via kagglehub...")
    dataset_path = kagglehub.dataset_download(
        "uciml/paySim-first-synthetic-fraud-detection-dataset"
    )
    print(f"Downloaded to cache: {dataset_path}")

    os.makedirs(RAW_DIR, exist_ok=True)

    for filename in os.listdir(dataset_path):
        if filename.endswith(".csv"):
            src = os.path.join(dataset_path, filename)
            dst = os.path.join(RAW_DIR, filename)
            if os.path.exists(dst) and not force:
                print(f"  {filename} already exists at {dst}, skipping")
            else:
                shutil.copy2(src, dst)
                print(f"  Copied {src} -> {dst}")

    if os.path.exists(csv_path):
        print(f"\nPaySim data ready at: {csv_path}")
    else:
        print(
            "\nWARNING: Expected CSV not found. "
            f"Files in {RAW_DIR}: {os.listdir(RAW_DIR)}"
        )
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download PaySim dataset from Kaggle"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if file exists",
    )
    args = parser.parse_args()
    download_paysim(force=args.force)
