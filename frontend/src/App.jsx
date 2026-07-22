import { Routes, Route, NavLink } from 'react-router-dom'
import Upload from './pages/Upload'
import TransactionAnalysis from './pages/TransactionAnalysis'
import ExplainabilityView from './pages/ExplainabilityView'

export default function App() {
  const linkClass = ({ isActive }) =>
    `px-4 py-2 rounded text-sm font-medium transition-colors ${
      isActive
        ? 'bg-accent/20 text-accent border-b-2 border-accent'
        : 'text-slate-300 hover:text-slate-100 hover:bg-slate-800'
    }`

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-xl font-bold tracking-tight text-slate-100">
              Fraud Detection
            </span>
            <span className="text-xs text-slate-500 bg-slate-800 px-2 py-0.5 rounded">
              Explainability Dashboard
            </span>
          </div>
          <nav className="flex gap-1">
            <NavLink to="/" end className={linkClass}>
              Upload
            </NavLink>
            <NavLink to="/transactions" className={linkClass}>
              Transactions
            </NavLink>
            <NavLink to="/explain" className={linkClass}>
              Explainability
            </NavLink>
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl mx-auto w-full px-4 py-6">
        <Routes>
          <Route path="/" element={<Upload />} />
          <Route path="/transactions" element={<TransactionAnalysis />} />
          <Route path="/explain" element={<ExplainabilityView />} />
        </Routes>
      </main>
    </div>
  )
}
