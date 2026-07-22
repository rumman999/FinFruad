import datetime
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from common.constants import RANDOM_SEED
from common.features import engineer_features

RESULTS_MD = os.path.join(os.path.dirname(os.path.dirname(__file__)), "RESULTS.md")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(config: dict) -> pd.DataFrame:
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        config["data"]["processed_path"],
    )
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} rows from {data_path}")
    return df


def prepare_features(df: pd.DataFrame, config: dict) -> tuple:
    df_feat = engineer_features(df)

    exclude = config["features"]["exclude"] + ["isFraud"]
    feature_cols = [c for c in df_feat.columns if c not in exclude]

    X = df_feat[feature_cols].copy()
    y = df_feat["isFraud"].values

    X = pd.get_dummies(X, drop_first=False)
    X = X.astype(float)

    print(f"Feature matrix: {X.shape[0]} rows, {X.shape[1]} columns")
    print(f"Features: {list(X.columns)}")

    return X, y, list(X.columns)


def train_model(X_train, y_train, X_val, y_val, config: dict) -> XGBClassifier:
    model_cfg = config["model"]
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

    print(f"Class ratio: {neg_count} neg / {pos_count} pos")
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(
        max_depth=model_cfg["max_depth"],
        learning_rate=model_cfg["learning_rate"],
        n_estimators=model_cfg["n_estimators"],
        subsample=model_cfg["subsample"],
        colsample_bytree=model_cfg["colsample_bytree"],
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        use_label_encoder=False,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=model_cfg["early_stopping_rounds"],
        verbose=True,
    )

    print(f"Best iteration: {model.best_iteration}")
    return model


def find_risk_thresholds(model, X_val, y_val, config: dict) -> dict:
    y_prob = model.predict_proba(X_val)[:, 1]
    tiers = config["risk_tiers"]
    thresholds = {}
    sorted_tiers = sorted(tiers.items(), key=lambda x: x[1])
    for tier_name, upper_bound in sorted_tiers:
        thresholds[tier_name] = upper_bound
    return thresholds


def risk_tier(prob: float, thresholds: dict) -> str:
    for tier_name, upper in thresholds.items():
        if prob < upper:
            return tier_name
    return "Critical"


def evaluate_model(
    model, X_test, y_test, thresholds: dict
) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print("\n" + "=" * 50)
    print("TEST SET EVALUATION")
    print("=" * 50)
    print(classification_report(y_test, y_pred))
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"{k}: {v:.4f}")

    print("\nRisk tier distribution on test set:")
    tiers = pd.cut(
        y_prob,
        bins=[0.0] + list(thresholds.values()),
        labels=list(thresholds.keys()),
        include_lowest=True,
    )
    print(tiers.value_counts().to_string())

    return metrics


def save_artifacts(
    model,
    scaler,
    feature_names: list,
    metrics: dict,
    config: dict,
    thresholds: dict,
) -> str:
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    model_filename = f"xgboost_v1_{date_str}.pkl"
    model_path = os.path.join(MODELS_DIR, model_filename)

    os.makedirs(MODELS_DIR, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "model": model_filename,
        "scaler": "scaler.pkl",
        "training_date": date_str,
        "config": config,
        "feature_names": feature_names,
        "risk_thresholds": thresholds,
        "test_metrics": metrics,
    }

    metadata_path = os.path.join(MODELS_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved: {model_path}")
    print(f"Scaler saved: {scaler_path}")
    print(f"Metadata saved: {metadata_path}")

    return model_filename


def update_results_md(metrics: dict, config: dict, model_filename: str) -> None:
    header = "# Results\n\n"
    entry = f"## Run: {datetime.datetime.now().isoformat()}\n\n"
    entry += f"- Model: `{model_filename}`\n"
    entry += f"- Dataset: `{config['data']['processed_path']}`\n"
    entry += f"- Seed: `{config['seed']}`\n\n"
    entry += "### Test Metrics\n\n"
    entry += "| Metric | Value |\n"
    entry += "|--------|-------|\n"
    for k, v in metrics.items():
        if k != "confusion_matrix":
            entry += f"| {k} | {v:.4f} |\n"
    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    entry += (
        f"\n### Confusion Matrix\n\n"
        f"| | Pred Neg | Pred Pos |\n"
        f"|---|---|---|\n"
        f"| Actual Neg | {cm[0][0]} | {cm[0][1]} |\n"
        f"| Actual Pos | {cm[1][0]} | {cm[1][1]} |\n"
    )
    entry += "\n---\n"

    existing = ""
    if os.path.exists(RESULTS_MD):
        with open(RESULTS_MD) as f:
            existing = f.read()
        if existing.startswith("# Results"):
            existing = existing[len("# Results\n"):]

    with open(RESULTS_MD, "w") as f:
        f.write(header)
        f.write(entry)
        if existing.strip():
            f.write(existing)

    print(f"Results logged to {RESULTS_MD}")


# TODO Phase 2: replace with Stratified K-Fold (k=5) on train+val, keep test held out
def main() -> None:
    config = load_config()
    df = load_data(config)

    X, y, feature_names = prepare_features(df, config)

    # Stratified 70/15/15 split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    print(
        f"\nSplit sizes — Train: {len(X_train):,}, "
        f"Val: {len(X_val):,}, Test: {len(X_test):,}"
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = train_model(X_train_scaled, y_train, X_val_scaled, y_val, config)

    thresholds = find_risk_thresholds(model, X_val_scaled, y_val, config)
    print(f"\nRisk thresholds (from val set): {thresholds}")

    metrics = evaluate_model(model, X_test_scaled, y_test, thresholds)

    model_filename = save_artifacts(
        model, scaler, feature_names, metrics, config, thresholds
    )
    update_results_md(metrics, config, model_filename)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
