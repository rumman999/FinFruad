from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    step: int = Field(..., description="Time step (1 hour per step)")
    type: str = Field(..., description="Transaction type: TRANSFER, CASH_OUT, DEBIT, PAYMENT, CASH_IN")
    amount: float = Field(..., ge=0)
    nameOrig: str = Field(..., description="Sender account ID")
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest: str = Field(..., description="Recipient account ID")
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)
    isFlaggedFraud: int = Field(0, ge=0, le=1)


class TransactionPrediction(BaseModel):
    transaction_index: int
    is_fraud: bool
    fraud_probability: float
    risk_tier: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: list[TransactionPrediction]


class ExplanationInput(BaseModel):
    step: int
    type: str
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float
    isFlaggedFraud: int = 0


class ExplanationFactor(BaseModel):
    feature: str
    shap_value: float
    template: str


class ExplanationResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_tier: str
    shap_values: list[ExplanationFactor]
    disclaimer: str
