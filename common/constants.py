RANDOM_SEED = 42

RAW_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud",
]

FEATURE_COLUMNS = [
    "amount",
    "type",
    "step",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

ENGINEERED_COLUMNS = [
    "balance_delta",
    "sender_txn_count",
    "amount_to_avg_ratio",
    "step_sin",
    "step_cos",
]

ALL_FEATURES = FEATURE_COLUMNS + ENGINEERED_COLUMNS

TARGET_COLUMN = "isFraud"

EXCLUDED_COLUMNS = ["isFlaggedFraud"]

SENDER_ID_COLUMN = "nameOrig"
STEP_COLUMN = "step"
TYPE_COLUMN = "type"

MAX_STEPS = 744

RISK_TIERS = {
    "Low": (0.0, 0.25),
    "Medium": (0.25, 0.50),
    "High": (0.50, 0.75),
    "Critical": (0.75, 1.0),
}

def risk_tier(probability: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= probability < hi:
            return tier
    return "Critical"
