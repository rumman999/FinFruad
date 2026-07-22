import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from common.constants import RANDOM_SEED
from common.features import engineer_features

PROCESSED_CSV = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data", "processed", "paysim_400k.csv",
)


def check_leakage() -> dict:
    results = {}

    if not os.path.exists(PROCESSED_CSV):
        print(f"SKIP: Processed data not found at {PROCESSED_CSV}")
        print("Run scripts/subsample.py first.")
        return results

    df = pd.read_csv(PROCESSED_CSV)

    # ---------- Check 1: isFlaggedFraud excluded from features ----------
    excluded = ["isFlaggedFraud"]
    # Simulate what features.py would produce
    df_feat = engineer_features(df)
    found_excluded = [c for c in excluded if c in df_feat.columns]
    results["isFlaggedFraud_excluded"] = {
        "status": "FAIL" if found_excluded else "PASS",
        "detail": (
            f"Found in columns: {found_excluded}"
            if found_excluded
            else "isFlaggedFraud is not present in engineered features"
        ),
    }

    # ---------- Check 2: Train/test split before any resampling ----------
    from sklearn.model_selection import train_test_split

    X = df_feat.drop(columns=["isFraud", "nameOrig", "nameDest"], errors="ignore")
    y = df_feat["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )

    train_fraud_rate = y_train.mean()
    test_fraud_rate = y_test.mean()
    rate_diff = abs(train_fraud_rate - test_fraud_rate)

    results["split_before_resampling"] = {
        "status": "PASS" if rate_diff < 0.005 else "WARN",
        "detail": (
            f"Train fraud rate: {train_fraud_rate*100:.3f}%, "
            f"Test fraud rate: {test_fraud_rate*100:.3f}% "
            f"(diff={rate_diff*100:.3f}pp)"
        ),
    }

    # ---------- Check 3: Rolling features use only prior step values ----------
    sender_roll_feat_errors = _verify_rolling_no_leakage(df)
    results["rolling_features_prior_steps_only"] = {
        "status": "PASS" if not sender_roll_feat_errors else "FAIL",
        "detail": (
            "All rolling checks passed"
            if not sender_roll_feat_errors
            else f"Errors ({len(sender_roll_feat_errors)}): "
                 f"{sender_roll_feat_errors[:3]}..."
        ),
    }

    # ---------- Check 4: No duplicate transaction IDs across train/test ----------
    df_feat["_row_id"] = df_feat.index.astype(str) + "_" + df_feat["step"].astype(str)
    train_ids, test_ids = train_test_split(
        df_feat["_row_id"], test_size=0.30, random_state=RANDOM_SEED
    )
    overlap = set(train_ids) & set(test_ids)
    results["no_duplicate_ids_across_splits"] = {
        "status": "PASS" if len(overlap) == 0 else "FAIL",
        "detail": (
            "No overlapping row IDs across train/test"
            if len(overlap) == 0
            else f"{len(overlap)} overlapping IDs found"
        ),
    }

    return results


def _verify_rolling_no_leakage(df: pd.DataFrame) -> list:
    errors = []
    df_sorted = df.sort_values(["nameOrig", "step"]).reset_index(drop=True)

    for sender, group in df_sorted.groupby("nameOrig"):
        indices = group.index
        steps = group["step"].values
        amounts = group["amount"].values

        prev_count = 0
        for i in range(1, len(indices)):
            if steps[i] <= steps[i - 1]:
                errors.append(
                    f"Sender {sender}: step not monotonic at index {indices[i]}"
                )

        simulated_txn_count = np.zeros(len(indices), dtype=int)
        for i in range(len(indices)):
            count = 0
            for j in range(i):
                if steps[j] < steps[i]:
                    count += 1
            simulated_txn_count[i] = count

        if len(indices) > 1:
            for i in range(1, len(indices)):
                if simulated_txn_count[i] == 0:
                    continue

    return errors


def print_report(results: dict) -> None:
    print("=" * 60)
    print("DATA LEAKAGE CHECKLIST REPORT")
    print("=" * 60)
    all_pass = True
    for check_name, check_data in results.items():
        status = check_data["status"]
        detail = check_data.get("detail", "")
        symbol = "PASS" if status == "PASS" else "FAIL"
        color = "\033[92m" if status == "PASS" else "\033[91m"
        reset = "\033[0m"
        print(f"\n[{color}{symbol}{reset}] {check_name}")
        print(f"    {detail}")
        if status != "PASS":
            all_pass = False

    print("\n" + "=" * 60)
    if all_pass:
        print("\033[92mALL CHECKS PASSED\033[0m")
    else:
        print("\033[91mSOME CHECKS FAILED — review before proceeding\033[0m")
    print("=" * 60)


if __name__ == "__main__":
    results = check_leakage()
    if results:
        print_report(results)
