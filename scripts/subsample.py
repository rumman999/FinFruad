import os

import pandas as pd

from common.constants import RANDOM_SEED

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
PROCESSED_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "processed"
)
RAW_CSV = os.path.join(RAW_DIR, "PS_20174392719_1491204439457_log.csv")
OUTPUT_CSV = os.path.join(PROCESSED_DIR, "paysim_400k.csv")

TOTAL_ROWS = 400_000
TARGET_FRAUD_ROWS = None  # keep all fraud rows


def subsample() -> None:
    print(f"Loading PaySim from {RAW_CSV}...")
    df = pd.read_csv(RAW_CSV)
    print(f"Full dataset: {len(df):,} rows, "
          f"fraud rate: {df['isFraud'].mean()*100:.4f}%")

    fraud = df[df["isFraud"] == 1].copy()
    non_fraud = df[df["isFraud"] == 0].copy()

    print(f"  Fraud rows: {len(fraud):,}")
    print(f"  Non-fraud rows: {len(non_fraud):,}")

    n_fraud = len(fraud)
    n_non_fraud_needed = TOTAL_ROWS - n_fraud

    if n_non_fraud_needed <= 0:
        raise ValueError(
            f"Fraud rows ({n_fraud}) already exceed target total ({TOTAL_ROWS}). "
            "Reduce target or adjust logic."
        )

    print(f"\nKeeping all {n_fraud} fraud rows.")
    print(
        f"Sampling {n_non_fraud_needed:,} non-fraud rows "
        f"(stratified by type)..."
    )

    non_fraud_sampled = (
        non_fraud.groupby("type", group_keys=False)
        .apply(
            lambda g: g.sample(
                min(len(g), int(n_non_fraud_needed * len(g) / len(non_fraud))),
                random_state=RANDOM_SEED,
            )
        )
        .reset_index(drop=True)
    )

    sampled = pd.concat([fraud, non_fraud_sampled], ignore_index=True)
    sampled = sampled.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"\nSubsampled dataset: {len(sampled):,} rows")
    print(f"  Fraud rows: {(sampled['isFraud'] == 1).sum():,}")
    print(f"  Non-fraud rows: {(sampled['isFraud'] == 0).sum():,}")
    print(f"  Fraud rate: {sampled['isFraud'].mean()*100:.4f}%")

    type_counts = sampled.groupby(["type", "isFraud"]).size().unstack(fill_value=0)
    print("\n  Per-type breakdown:")
    print(type_counts.to_string())

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    sampled.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    subsample()
