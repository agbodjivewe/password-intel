import { useEffect, useState } from "react";
import { fetchMetrics } from "../api";

const NICE = {
  DecisionTree: "Decision Tree", RandomForest: "Random Forest",
  KNN: "KNN", SVM_RBF: "SVM (RBF)", LogisticRegression: "Régression logistique",
};
const LABELS = ["Faible", "Moyen", "Fort"];

export default function ModelComparison() {
  const [m, setM] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    fetchMetrics().then(setM).catch((e) => setErr(String(e)));
  }, []);

  if (err) return <p className="muted">Métriques indisponibles — lancez <code>python src/train.py</code>.</p>;
  if (!m) return <p className="muted">Chargement des métriques…</p>;

  const rows = Object.entries(m.models).sort(
    (a, b) => b[1].test_f1_macro - a[1].test_f1_macro
  );

  return (
    <>
      <table>
        <thead>
          <tr>
            <th>Modèle</th><th>Accuracy</th><th>F1-macro</th>
            <th>F1-macro (CV)</th><th>Entraînement</th><th>Complexité</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name} className={name === m.champion ? "champ" : undefined}>
              <td>{NICE[name] ?? name}{name === m.champion ? " ★" : ""}</td>
              <td className="num">{r.test_accuracy.toFixed(4)}</td>
              <td className="num">{r.test_f1_macro.toFixed(4)}</td>
              <td className="num">{r.cv_f1_macro.toFixed(4)}</td>
              <td className="num">{r.fit_time_s.toFixed(2)} s</td>
              <td>{r.complexity}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h4 className="cm-title">Matrice de confusion — {NICE[m.champion] ?? m.champion}</h4>
      <ConfusionMatrix matrix={m.models[m.champion].confusion_matrix} />
    </>
  );
}

function ConfusionMatrix({ matrix }) {
  const max = Math.max(...matrix.flat());
  return (
    <table className="cm">
      <thead>
        <tr><th /><th colSpan={3} className="cm-head">Prédit</th></tr>
        <tr><th>Réel</th>{LABELS.map((l) => <th key={l}>{l}</th>)}</tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => (
          <tr key={i}>
            <th>{LABELS[i]}</th>
            {row.map((v, j) => (
              <td key={j} className="num cm-cell"
                  style={{ background: `rgba(${i === j ? "16,185,129" : "244,63,94"},${(v / max) * 0.4 + 0.02})` }}>
                {v}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
