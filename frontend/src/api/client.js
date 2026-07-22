const API_BASE = '/api';

/**
 * @typedef {Object} TransactionInput
 * @property {number} step
 * @property {string} type
 * @property {number} amount
 * @property {string} nameOrig
 * @property {number} oldbalanceOrg
 * @property {number} newbalanceOrig
 * @property {string} nameDest
 * @property {number} oldbalanceDest
 * @property {number} newbalanceDest
 * @property {number} [isFlaggedFraud]
 */

/**
 * @typedef {Object} TransactionPrediction
 * @property {number} transaction_index
 * @property {boolean} is_fraud
 * @property {number} fraud_probability
 * @property {string} risk_tier
 * @property {number} confidence
 */

/**
 * @typedef {Object} PredictionResponse
 * @property {TransactionPrediction[]} predictions
 */

/**
 * @typedef {Object} ExplanationFactor
 * @property {string} feature
 * @property {number} shap_value
 * @property {string} template
 */

/**
 * @typedef {Object} ExplanationResponse
 * @property {boolean} is_fraud
 * @property {number} fraud_probability
 * @property {string} risk_tier
 * @property {ExplanationFactor[]} shap_values
 * @property {string} disclaimer
 */

/**
 * Predict fraud for a batch of transactions.
 * @param {TransactionInput[]} transactions
 * @returns {Promise<PredictionResponse>}
 */
export async function predict(transactions) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(transactions),
  });
  if (!res.ok) {
    throw new Error(`Predict failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/**
 * Get SHAP explanation for a single transaction.
 * @param {TransactionInput} transaction
 * @returns {Promise<ExplanationResponse>}
 */
export async function explain(transaction) {
  const res = await fetch(`${API_BASE}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(transaction),
  });
  if (!res.ok) {
    throw new Error(`Explain failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/**
 * Health check.
 * @returns {Promise<{status: string, model_loaded: boolean}>}
 */
export async function health() {
  const res = await fetch(`${API_BASE}/health`);
  return res.json();
}
