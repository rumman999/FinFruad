import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { predict } from '../api/client'

const REQUIRED_COLS = [
  'step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg',
  'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest',
]

function parseCSV(text) {
  const lines = text.trim().split('\n')
  if (lines.length < 2) return { headers: [], rows: [], error: 'File is empty' }
  const headers = lines[0].split(',').map(h => h.trim())
  const rows = []
  for (let i = 1; i < lines.length; i++) {
    const vals = lines[i].split(',').map(v => v.trim())
    if (vals.length === headers.length) {
      const row = {}
      headers.forEach((h, j) => { row[h] = vals[j] })
      rows.push(row)
    }
  }
  return { headers, rows, error: null }
}

function toTransactionInput(row) {
  return {
    step: parseInt(row.step, 10) || 0,
    type: row.type,
    amount: parseFloat(row.amount) || 0,
    nameOrig: row.nameOrig,
    oldbalanceOrg: parseFloat(row.oldbalanceOrg) || 0,
    newbalanceOrig: parseFloat(row.newbalanceOrig) || 0,
    nameDest: row.nameDest,
    oldbalanceDest: parseFloat(row.oldbalanceDest) || 0,
    newbalanceDest: parseFloat(row.newbalanceDest) || 0,
    isFlaggedFraud: parseInt(row.isFlaggedFraud, 10) || 0,
  }
}

export default function Upload() {
  const [rows, setRows] = useState(null)
  const [headers, setHeaders] = useState(null)
  const [predictions, setPredictions] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const fileRef = useRef(null)
  const navigate = useNavigate()

  function handleFile(e) {
    const file = e.target.files[0]
    if (!file) return
    setError(null)
    setPredictions(null)

    const reader = new FileReader()
    reader.onload = (evt) => {
      const { headers: h, rows: r, error: parseErr } = parseCSV(evt.target.result)
      if (parseErr) { setError(parseErr); return }

      const missing = REQUIRED_COLS.filter(c => !h.includes(c))
      if (missing.length > 0) {
        setError(`Missing required columns: ${missing.join(', ')}`)
        return
      }

      setHeaders(h)
      setRows(r)
    }
    reader.readAsText(file)
  }

  async function handleSubmit() {
    if (!rows || rows.length === 0) return
    setLoading(true)
    setError(null)
    try {
      const payload = rows.map(toTransactionInput)
      const result = await predict(payload)
      setPredictions(result.predictions)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function handleViewResults() {
    if (predictions) {
      navigate('/transactions', { state: { predictions, rows: rows.map(toTransactionInput) } })
    }
  }

  const fraudCount = predictions ? predictions.filter(p => p.is_fraud).length : 0
  const criticalCount = predictions ? predictions.filter(p => p.risk_tier === 'Critical').length : 0

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Upload Transactions</h1>
        <p className="text-slate-400 text-sm mt-1">
          Upload a CSV file containing PaySim transactions for fraud analysis.
        </p>
      </div>

      <div className="border-2 border-dashed border-slate-700 rounded-lg p-8 text-center hover:border-slate-500 transition-colors">
        <input
          ref={fileRef}
          type="file"
          accept=".csv"
          onChange={handleFile}
          className="hidden"
        />
        <button
          onClick={() => fileRef.current.click()}
          className="bg-slate-800 hover:bg-slate-700 text-slate-200 px-6 py-3 rounded-lg font-medium transition-colors"
        >
          {rows ? 'Choose a different file' : 'Select CSV file'}
        </button>
        <p className="text-slate-500 text-xs mt-2">
          Expects PaySim format: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest
        </p>
      </div>

      {error && (
        <div className="bg-red-900/30 border border-red-700/50 rounded-lg p-4 text-red-300 text-sm">
          {error}
        </div>
      )}

      {rows && rows.length > 0 && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-sm text-slate-400">
              Parsed {rows.length} transactions
            </span>
            <button
              onClick={handleSubmit}
              disabled={loading}
              className="bg-accent hover:bg-blue-600 text-white px-6 py-2 rounded-lg font-medium transition-colors disabled:opacity-50"
            >
              {loading ? 'Analyzing...' : 'Analyze Transactions'}
            </button>
          </div>

          <div className="overflow-x-auto border border-slate-800 rounded-lg">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-900 text-slate-400">
                  <th className="px-3 py-2 text-left">#</th>
                  {headers.slice(0, 6).map(h => (
                    <th key={h} className="px-3 py-2 text-left">{h}</th>
                  ))}
                  <th className="px-3 py-2 text-left">...</th>
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, 10).map((row, i) => (
                  <tr key={i} className="border-t border-slate-800 text-slate-300">
                    <td className="px-3 py-2 text-slate-500">{i + 1}</td>
                    {headers.slice(0, 6).map(h => (
                      <td key={h} className="px-3 py-2">{row[h]}</td>
                    ))}
                    <td className="px-3 py-2 text-slate-500">...</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {predictions && (
            <div className="bg-slate-900 border border-slate-800 rounded-lg p-4 space-y-3">
              <h3 className="font-semibold text-lg">Analysis Complete</h3>
              <div className="grid grid-cols-3 gap-4">
                <div className="bg-slate-800/50 rounded p-3 text-center">
                  <div className="text-2xl font-bold text-slate-100">{rows.length}</div>
                  <div className="text-xs text-slate-400">Total</div>
                </div>
                <div className="bg-slate-800/50 rounded p-3 text-center">
                  <div className="text-2xl font-bold text-red-400">{fraudCount}</div>
                  <div className="text-xs text-slate-400">Fraud Predicted</div>
                </div>
                <div className="bg-slate-800/50 rounded p-3 text-center">
                  <div className="text-2xl font-bold text-orange-400">{criticalCount}</div>
                  <div className="text-xs text-slate-400">Critical Risk</div>
                </div>
              </div>
              <button
                onClick={handleViewResults}
                className="bg-accent hover:bg-blue-600 text-white px-6 py-2 rounded-lg font-medium transition-colors"
              >
                View Detailed Results
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
