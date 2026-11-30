const SEVERITY_LABEL = {
  critique: "Critique", eleve: "Élevé", moyen: "Moyen",
  faible: "Mineur", info: "Info",
};

export default function Recommendations({ items }) {
  return (
    <>
      {items.map((r, i) => (
        <div className={`rec rec-${r.severity}`} key={i}>
          <div className="rec-head">
            <span className="rec-sev">{SEVERITY_LABEL[r.severity]}</span>
            <strong>{r.title}</strong>
          </div>
          <p>{r.detail}</p>
          {r.gain && <p className="rec-gain">→ {r.gain}</p>}
        </div>
      ))}
    </>
  );
}
