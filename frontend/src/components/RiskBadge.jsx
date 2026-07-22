const tierColors = {
  Low: 'bg-green-900/40 text-green-400 border-green-700',
  Medium: 'bg-yellow-900/40 text-yellow-400 border-yellow-700',
  High: 'bg-orange-900/40 text-orange-400 border-orange-700',
  Critical: 'bg-red-900/40 text-red-400 border-red-700',
}

export default function RiskBadge({ tier }) {
  const color = tierColors[tier] || tierColors.Low
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-semibold border ${color}`}>
      {tier}
    </span>
  )
}
