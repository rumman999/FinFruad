import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
} from 'recharts'
import { explain } from '../api/client'
import RiskBadge from '../components/RiskBadge'
import SkeletonLoader from '../components/SkeletonLoader'

const SHAP_COLORS = {
  positive: '#ef4444',
  negative: '#22c55e',
}

export default function ExplainabilityView() {
  const location = useLocation()
  const navigate = useNavigate()
  const transaction = location.state?.transaction

  const [manualInput, setManualInput] = useState('')
  const [manualTxn, setManualTxn] = useState(null)

  const txn = manualTxn || transaction

  const { data, isLoading, error } = useQuery({
    queryKey: ['explain', txn?.nameOrig, txn?.step, txn?.amount],
    queryFn: () => explain(txn),
    enabled: !!txn,
    staleTime: 1000 * 60 * 10,
  })

  function handleManualLookup() {
    try {
      const parsed = JSON.parse(manualInput)
      setManualTxn(parsed)
    } catch {
      alert('Invalid JSON. Paste a valid transaction object.')
    }
  }

  function chartData(shapValues) {
    if (!shapValues) return []
    return shapValues.map(sv => ({
      name: sv.feature.replace(/_/g, ' '),
      value: sv.shap_value,
      fill: sv.shap_value >= 0 ? SHAP_COLORS.positive : SHAP_COLORS.negative,
    }))
  }

  if (!txn) {
    return (
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold">Explainability View</h1>
          <p className="text-slate-400 text-sm mt-1">
            View SHAP-based explanations for individual transactions.
          </p>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-6 space-y-4">
          <h2 className="font-semibold">Look Up a Transaction</h2>
          <p className="text-sm text-slate-400">
            Paste a transaction JSON object below, or click "Explain" from
            the Transaction Analysis page.
          </p>
          <textarea
            value={manualInput}
            onChange={e => setManualInput(e.target.value)}
            placeholder='{"step": 1, "type": "TRANSFER", "amount": 10000, ...}'
            rows={6}
            className="w-full bg-slate-800 border border-slate-700 rounded-lg p-3 text-sm text-slate-200 placeholder-slate-500 font-mono"
          />
          <button
            onClick={handleManualLookup}
            className="bg-accent hover:bg-blue-600 text-white px-6 py-2 rounded-lg font-medium transition-colors"
          >
            Explain Transaction
          </button>
        </div>
      </div>
    )
  }

  if (isLoading) {
    return (
      <div className="space-y-6">
        <h1 className="text-2xl font-bold">Explainability View</h1>
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-6">
          <SkeletonLoader lines={8} />
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-900/30 border border-red-700/50 rounded-lg p-4 text-red-300 text-sm">
        Error: {error.message}
      </div>
    )
  }

  const shapChart = chartData(data.shap_values)

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Explainability View</h1>
          <p className="text-slate-400 text-sm mt-1">
            Per-transaction SHAP explanation
          </p>
        </div>
        <button
          onClick={() => navigate('/transactions')}
          className="text-sm text-accent hover:text-blue-300 transition-colors"
        >
          Back to Transactions
        </button>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-lg p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <span className="text-sm text-slate-400">Transaction</span>
            <div className="font-mono text-xs text-slate-500 mt-1">
              {txn.nameOrig} → {txn.nameDest} | {txn.type} | ${txn.amount}
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-sm text-slate-400">
              {data.is_fraud ? 'Fraud' : 'Legitimate'}
            </span>
            <RiskBadge tier={data.risk_tier} />
          </div>
        </div>

        <div className="border-t border-slate-800 pt-4">
          <h3 className="text-sm font-semibold text-slate-300 mb-3">
            SHAP Feature Contributions
          </h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart
              data={shapChart}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 120, bottom: 5 }}
            >
              <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                width={110}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#1e293b',
                  border: '1px solid #334155',
                  borderRadius: '8px',
                  color: '#e2e8f0',
                  fontSize: '12px',
                }}
                formatter={(val) => [val.toFixed(4), 'SHAP Value']}
              />
              <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                {shapChart.map((entry, i) => (
                  <Cell key={i} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="border-t border-slate-800 pt-4 space-y-3">
          <h3 className="text-sm font-semibold text-slate-300">
            Human-Readable Factors
          </h3>
          {data.shap_values.slice(0, 5).map((factor, i) => (
            <div
              key={i}
              className="bg-slate-800/50 rounded p-3 border border-slate-700/50"
            >
              <div className="flex items-start gap-2">
                <span
                  className={`mt-0.5 w-2 h-2 rounded-full flex-shrink-0 ${
                    factor.shap_value >= 0 ? 'bg-red-500' : 'bg-green-500'
                  }`}
                />
                <div className="text-sm text-slate-200">{factor.template}</div>
              </div>
              <div className="text-xs text-slate-500 mt-1 ml-4">
                SHAP contribution: {factor.shap_value >= 0 ? '+' : ''}
                {factor.shap_value.toFixed(4)}
              </div>
            </div>
          ))}
        </div>
      </div>

      {data.disclaimer && (
        <div className="bg-slate-900/50 border border-slate-800 rounded-lg p-4 text-xs text-slate-500 leading-relaxed">
          {data.disclaimer}
        </div>
      )}
    </div>
  )
}
