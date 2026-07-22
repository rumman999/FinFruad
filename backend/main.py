from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.config import load_latest_model
from backend.explainer import Explainer
from backend.schemas import (
    ExplanationInput,
    ExplanationResponse,
    ExplanationFactor,
    PredictionResponse,
    TransactionInput,
    TransactionPrediction,
)
from common.constants import risk_tier
from common.features import engineer_features

import pandas as pd

app = FastAPI(
    title="Financial Fraud Detection API",
    description="Phase 1: XGBoost model with SHAP explainability",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_scaler = None
_feature_names = None
_risk_thresholds = None
_metadata = None
_explainer: Explainer | None = None


@app.on_event("startup")
def load_artifacts():
    global _model, _scaler, _feature_names, _risk_thresholds, _metadata, _explainer
    try:
        _model, _scaler, _feature_names, _risk_thresholds, _metadata = (
            load_latest_model()
        )
        _explainer = Explainer(
            _model, _scaler, _feature_names, _risk_thresholds
        )
        print(
            f"Loaded model: {_metadata['model']} "
            f"({len(_feature_names)} features)"
        )
    except FileNotFoundError as e:
        print(f"WARNING: {e}")


@app.get("/health")
def health():
    model_loaded = _model is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_version": _metadata.get("model", "none") if _metadata else "none",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transactions: list[TransactionInput]):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    records = [t.model_dump() for t in transactions]
    df = pd.DataFrame(records)
    df_feat = engineer_features(df)

    X = df_feat[[c for c in _feature_names if c in df_feat.columns]].copy()
    X = pd.get_dummies(X, drop_first=False)
    for col in _feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[_feature_names]
    X_scaled = _scaler.transform(X.values.astype(float))

    probs = _model.predict_proba(X_scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)

    results = []
    for i, (prob, pred) in enumerate(zip(probs, preds)):
        results.append(
            TransactionPrediction(
                transaction_index=i,
                is_fraud=bool(pred),
                fraud_probability=round(float(prob), 6),
                risk_tier=risk_tier(float(prob)),
                confidence=round(
                    float(prob) if pred else 1.0 - float(prob), 6
                ),
            )
        )

    return PredictionResponse(predictions=results)


@app.post("/explain", response_model=ExplanationResponse)
def explain(transaction: ExplanationInput):
    if _explainer is None:
        raise HTTPException(status_code=503, detail="Explainer not loaded")

    result = _explainer.explain(transaction.model_dump())

    factors = [
        ExplanationFactor(**f) for f in result["shap_values"]
    ]

    return ExplanationResponse(
        is_fraud=result["is_fraud"],
        fraud_probability=result["fraud_probability"],
        risk_tier=result["risk_tier"],
        shap_values=factors,
        disclaimer=result["disclaimer"],
    )
