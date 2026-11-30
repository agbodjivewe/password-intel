/** Barres SHAP signées : à droite ce qui soutient la classe prédite,
 *  à gauche ce qui s'y oppose. Normalisé par le maximum absolu pour que
 *  la plus grande contribution occupe toujours la demi-largeur. */
export default function ShapChart({ items, baseValue }) {
  if (!items.length) return <p className="muted">Aucune contribution significative.</p>;
  const max = Math.max(...items.map((d) => Math.abs(d.shap)));

  return (
    <>
      <div className="bars">
        {items.map((d) => {
          const w = (Math.abs(d.shap) / max) * 50;
          const positive = d.shap > 0;
          const color = positive ? "#10b981" : "#f43f5e";
          return (
            <div className="bar-row" key={d.feature}>
              <span className="bar-name" title={d.label}>{d.label}</span>
              <span className="bar-track">
                <span className="bar-axis" />
                <span className="bar-fill" style={{
                  left: positive ? "50%" : `${50 - w}%`,
                  width: `${w}%`,
                  background: color,
                }} />
              </span>
              <span className="bar-val" style={{ color }}>
                {positive ? "+" : ""}{d.shap.toFixed(3)}
              </span>
              <span className="bar-obs">
                {Number.isInteger(d.value) ? d.value : d.value.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>
      <p className="bar-legend">
        <span className="dot" style={{ background: "#10b981" }} />soutient la classe prédite
        <span className="dot" style={{ background: "#f43f5e" }} />s'y oppose
        &nbsp;·&nbsp; valeur de base : {baseValue.toFixed(3)}
      </p>
    </>
  );
}
