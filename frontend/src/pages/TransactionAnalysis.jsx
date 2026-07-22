import { useState, useEffect, useMemo } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { predict } from '../api/client'
import RiskBadge from '../components/RiskBadge'

export default function TransactionAnalysis() {
  const location = useLocation()
  const navigate = useNavigate()
  const [predictions, setPredictions] = useState(
    location.state?.predictions || null
  )
  const [transactions, setTransactions] = useState(
    location.state?.rows || []
  )
  const [filter, setFilter] = useState('all')
  const [search, setSearch] = useState('')

  useEffect(() => {
    if (!predictions && transactions.length === 0) {
      navigate('/', { replace: true })
    }
  }, [predictions, transactions, navigate])

  const enriched = useMemo(() => {
    if (!predictions || transactions.length === 0) return []
    return predictions.map((p, i) => ({
      ...p,
      ...transactions[i],
    }))
  }, [predictions, transactions])

  const filtered = useMemo(() => {
    let list = enriched
    if (filter === 'fraud') list = list.filter(p => p.is_fraud)
    if (filter === 'critical') list = list.filter(p => p.risk_tier === 'Critical')
    if (filter === 'high') list = list.filter(p => p.risk_tier === 'High')
    if (search) {
      const q = search.toLowerCase()
      list = list.filter(
        t =>
          t.nameOrig.toLowerCase().includes(q) ||
          t.nameDest.toLowerCase().includes(q)
      )
    }
    return list
  }, [enriched, filter, search])

  function handleExplain(txn) {
    navigate('/explain', { state: { transaction: txn } })
  }

  if (!predictions) {
    return (
      <div className="text-center py-12 text-slate-500">
        No transaction data loaded. Upload a CSV first.
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Transaction Analysis</h1>
        <p className="text-slate-400 text-sm mt-1">
          Review predictions for {enriched.length} transactions.
        </p>
      </div>

      <div className="flex gap-4 items-center flex-wrap">
        <div className="flex gap-1 bg-slate-900 rounded-lg p-1 border border-slate-800">
          {['all', 'fraud', 'high', 'critical'].map(f => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1.5 rounded text-xs font-medium capitalize transition-colors ${
                filter === f
                  ? 'bg-accent text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {f === 'all' ? 'All' : f === 'fraud' ? 'Fraud' : f}
            </button>
          ))}
        </div>
        <input
          type="text"
          placeholder="Search by account ID..."
          value={search}
          onChange={e => setSearch(e.target.value)}
          className="bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-sm text-slate-200 placeholder-slate-500 flex-1 min-w-[200px]"
        />
      </div>

      <div className="overflow-x-auto border border-slate-800 rounded-lg">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-900 text-slate-400">
              <th className="px-3 py-2 text-left">#</th>
              <th className="px-3 py-2 text-left">Type</th>
              <th className="px-3 py-2 text-right">Amount</th>
              <th className="px-3 py-2 text-left">Sender</th>
              <th className="px-3 py-2 text-left">Recipient</th>
              <th className="px-3 py-2 text-center">Risk</th>
              <th className="px-3 py-2 text-right">Confidence</th>
              <th className="px-3 py-2 text-center">Explain</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((t, i) => (
              <tr
                key={i}
                className="border-t border-slate-800 text-slate-300 hover:bg-slate-900/50"
              >
                <td className="px-3 py-2 text-slate-500">{t.transaction_index + 1}</td>
                <td className="px-3 py-2">{t.type}</td>
                <td className="px-3 py-2 text-right font-mono">
                  {typeof t.amount === 'number'
                    ? t.amount.toFixed(2)
                    : parseFloat(t.amount || 0).toFixed(2)}
                </td>
                <td className="px-3 py-2 font-mono text-xs">{t.nameOrig}</td>
                <td className="px-3 py-2 font-mono text-xs">{t.nameDest}</td>
                <td className="px-3 py-2 text-center">
                  <RiskBadge tier={t.risk_tier} />
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {(t.confidence * 100).toFixed(1)}%
                </td>
                <td className="px-3 py-2 text-center">
                  <button
                    onClick={() => handleExplain(t)}
                    className="text-xs text-accent hover:text-blue-300 transition-colors"
                  >
                    Explain
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {filtered.length === 0 && (
        <div className="text-center py-8 text-slate-500">
          No transactions match the current filter.
        </div>
      )}
    </div>
  )
}
