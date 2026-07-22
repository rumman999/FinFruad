import numpy as np
import shap

from common.constants import risk_tier as tier_from_prob

CAUSATION_DISCLAIMER = (
    "SHAP values show the model's calculated contribution of each feature "
    "to this prediction. They indicate correlation, not causation. A high "
    "SHAP value does not prove actual fraud — it only reflects what the "
    "model learned from the synthetic PaySim dataset. Do not treat this "
    "output as definitive evidence of fraudulent activity."
)

def _tier_explain(feature: str, shap_value: float, context: dict) -> str:
    if feature == "balance_delta":
        delta = context.get("balance_delta", 0)
        return (
            f"balance inconsistency: the sender's post-transaction balance "
            f"differs from the expected (old_balance - amount) by ${delta:.2f}, "
            f"which is a pattern associated with simulated fraud in PaySim."
        )
    elif feature == "sender_txn_count":
        count = int(context.get("sender_txn_count", 0))
        count_label = "transaction" if count == 1 else "transactions"
        activity = "unusually low" if count < 5 else "consistent with normal activity"
        return (
            f"sender transaction history: this sender completed "
            f"{count} prior {count_label}, "
            f"which is {activity} "
            f"relative to the dataset."
        )
    elif feature == "amount_to_avg_ratio":
        ratio = context.get("amount_to_avg_ratio", 1.0)
        if ratio > 2:
            size_label = "unusually high"
        elif ratio > 1.2:
            size_label = "slightly elevated"
        else:
            size_label = "consistent"
        return (
            f"transaction amount was {size_label} "
            f"relative to this account's historical average "
            f"(ratio: {ratio:.2f}x the sender's typical amount)."
        )
    elif feature in ("step_sin", "step_cos"):
        return (
            "this transaction occurred at a time-of-day period "
            "that the model associates with elevated fraud risk."
        )
    else:
        return f"{feature}: contribution {shap_value:+.4f}"


class Explainer:
    def __init__(self, model, scaler, feature_names, risk_thresholds):
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.risk_thresholds = risk_thresholds
        self._explainer = shap.TreeExplainer(model)

    def explain(self, raw_features: dict) -> dict:
        import pandas as pd

        df = pd.DataFrame([raw_features])
        df_feat = self._engineer_features_inference(df)

        X = df_feat[[c for c in self.feature_names if c in df_feat.columns]].copy()
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]
        X = X.astype(float)
        X_scaled = self.scaler.transform(X.values)

        prob = float(self.model.predict_proba(X_scaled)[0, 1])
        pred = int(prob >= 0.5)

        shap_values = self._explainer.shap_values(X_scaled)
        if isinstance(shap_values, list):
            shap_vals = shap_values[1][0]
        else:
            shap_vals = shap_values[0]

        top_indices = np.argsort(np.abs(shap_vals))[::-1]

        factors = []
        for idx in top_indices:
            feat = self.feature_names[idx]
            sv = float(shap_vals[idx])
            template_text = _tier_explain(feat, sv, raw_features)
            factors.append({
                "feature": feat,
                "shap_value": round(sv, 6),
                "template": template_text,
            })

        return {
            "is_fraud": bool(pred),
            "fraud_probability": round(prob, 6),
            "risk_tier": tier_from_prob(prob),
            "shap_values": factors,
            "disclaimer": CAUSATION_DISCLAIMER,
        }

    def _engineer_features_inference(self, df):
        from common.features import engineer_features
        return engineer_features(df)
