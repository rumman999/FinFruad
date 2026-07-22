import numpy as np
import pandas as pd

from common.constants import (
    ENGINEERED_COLUMNS,
    MAX_STEPS,
    SENDER_ID_COLUMN,
    STEP_COLUMN,
    TYPE_COLUMN,
)

INTERNAL_COLUMNS = ["sender_avg_amount"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result = _encode_type(result)
    result = _compute_balance_delta(result)
    result = _compute_sender_rolling_features(result)
    result = _encode_step_cyclical(result)

    drop_cols = ["isFlaggedFraud"] + INTERNAL_COLUMNS
    drop_cols = [c for c in drop_cols if c in result.columns]
    if drop_cols:
        result = result.drop(columns=drop_cols)

    return result


def _encode_type(df: pd.DataFrame) -> pd.DataFrame:
    type_dummies = pd.get_dummies(df[TYPE_COLUMN], prefix="type")
    type_dummies = type_dummies.astype(int)
    result = pd.concat([df, type_dummies], axis=1)
    result = result.drop(columns=[TYPE_COLUMN])
    return result


def _compute_balance_delta(df: pd.DataFrame) -> pd.DataFrame:
    expected_new_balance = df["oldbalanceOrg"] - df["amount"]
    df["balance_delta"] = np.abs(expected_new_balance - df["newbalanceOrig"])
    df["balance_delta"] = df["balance_delta"].clip(lower=0)
    return df


def _compute_sender_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df_sorted = df.sort_values([SENDER_ID_COLUMN, STEP_COLUMN]).reset_index(drop=True)

    df_sorted["sender_txn_count"] = 0
    df_sorted["sender_avg_amount"] = np.nan
    df_sorted["amount_to_avg_ratio"] = 1.0

    for sender, group in df_sorted.groupby(SENDER_ID_COLUMN):
        indices = group.index
        amounts = group["amount"].values

        cumulative_sum = 0.0
        cumulative_count = 0

        for i in range(len(indices)):
            idx = indices[i]
            if cumulative_count > 0:
                avg_prev = cumulative_sum / cumulative_count
                df_sorted.at[idx, "sender_txn_count"] = cumulative_count
                df_sorted.at[idx, "sender_avg_amount"] = avg_prev
                df_sorted.at[idx, "amount_to_avg_ratio"] = (
                    amounts[i] / avg_prev if avg_prev > 0 else 1.0
                )

            cumulative_sum += amounts[i]
            cumulative_count += 1

    df_sorted["sender_txn_count"] = df_sorted["sender_txn_count"].fillna(0).astype(int)
    df_sorted["amount_to_avg_ratio"] = df_sorted["amount_to_avg_ratio"].fillna(1.0)
    df_sorted["amount_to_avg_ratio"] = df_sorted["amount_to_avg_ratio"].clip(
        lower=0.0, upper=1e6
    )

    return df_sorted.sort_index()


def _encode_step_cyclical(df: pd.DataFrame) -> pd.DataFrame:
    df["step_sin"] = np.sin(2 * np.pi * df[STEP_COLUMN] / MAX_STEPS)
    df["step_cos"] = np.cos(2 * np.pi * df[STEP_COLUMN] / MAX_STEPS)
    return df
