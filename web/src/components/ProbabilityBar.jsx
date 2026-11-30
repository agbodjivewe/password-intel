const COLORS = { Faible: "#f43f5e", Moyen: "#f59e0b", Fort: "#10b981" };
const ORDER = ["Faible", "Moyen", "Fort"];

export default function ProbabilityBar({ probabilities }) {
  return (
    <>
      <div className="pb">
        {ORDER.map((l) =>
          probabilities[l] > 0.001 ? (
            <div key={l} className="pb-seg"
                 title={`${l} ${(probabilities[l] * 100).toFixed(1)} %`}
                 style={{ width: `${probabilities[l] * 100}%`, background: COLORS[l] }} />
          ) : null
        )}
      </div>
      <div className="pb-keys">
        {ORDER.map((l) => (
          <span key={l}>
            <i style={{ background: COLORS[l] }} />
            {l} <b>{(probabilities[l] * 100).toFixed(1)} %</b>
          </span>
        ))}
      </div>
    </>
  );
}
