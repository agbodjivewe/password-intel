import { useCallback, useEffect, useRef, useState } from "react";
import { analyze } from "./api";
import FeatureGrid from "./components/FeatureGrid";
import FeatureRadar from "./components/FeatureRadar";
import Gauge from "./components/Gauge";
import ModelComparison from "./components/ModelComparison";
import ProbabilityBar from "./components/ProbabilityBar";
import Recommendations from "./components/Recommendations";
import ShapChart from "./components/ShapChart";

const EXAMPLES = ["123456", "azerty123", "P@ssw0rd", "Soleil2024!", "aaaaaaaa",
                  "abcabcabc", "Casablanca1998", "cerise-nuage-faucon-7",
                  "k7#Qv!mZ2rLp9Xw"];
const DEBOUNCE_MS = 180;

export default function App() {
  const [pwd, setPwd] = useState("");
  const [revealed, setRevealed] = useState(false);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const abortRef = useRef(null);

  const run = useCallback((value) => {
    abortRef.current?.abort();              // annule la requête encore en vol
    if (!value) { setData(null); setError(null); setBusy(false); return; }
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    analyze(value, ctrl.signal)
      .then((r) => { setData(r); setError(null); })
      .catch((e) => {
        if (e.name !== "AbortError")
          setError("API injoignable — lancez : uvicorn api.main:app --reload");
      })
      .finally(() => { if (!ctrl.signal.aborted) setBusy(false); });
  }, []);

  useEffect(() => {
    const t = setTimeout(() => run(pwd), DEBOUNCE_MS);   // debounce de frappe
    return () => clearTimeout(t);
  }, [pwd, run]);

  // Le mot de passe ne quitte jamais l'état local du composant :
  // il n'est ni persisté, ni placé dans l'URL, ni écrit en localStorage.
  return (
    <div className="wrap">
      <header>
        <span className="kicker"><i />Master 2 Data Science &amp; IA · Projet de cybersécurité</span>
        <h1>Analyse intelligente<br /><em>des mots de passe</em></h1>
        <p className="lede">
          Classification de robustesse par Machine Learning explicable. Le modèle
          n'applique pas une grille de règles : il a appris à reconnaître des
          structures prévisibles — motifs clavier, bases lexicales, substitutions
          leet, patron mot + année — puis justifie chacune de ses décisions via SHAP.
        </p>
      </header>

      <div className="inputcard">
        <label htmlFor="pwd">Mot de passe de test — utilisez un exemple fictif</label>
        <div className="ifield">
          <input id="pwd" type={revealed ? "text" : "password"} value={pwd}
                 autoComplete="off" spellCheck={false} maxLength={128}
                 placeholder="Saisissez une chaîne à analyser…"
                 onChange={(e) => setPwd(e.target.value)} />
          <button id="toggle" type="button" onClick={() => setRevealed((v) => !v)}>
            {revealed ? "Masquer" : "Afficher"}
          </button>
        </div>
        <div className="meta-row">
          <span className="privacy">🔒 Aucune persistance, aucun journal, aucun service externe.</span>
          <span>
            {pwd.length} caractères
            {data && <> · modèle <b>{data.model}</b></>}
            {busy && " · analyse…"}
          </span>
        </div>
        <div className="chips">
          {EXAMPLES.map((e) => (
            <button className="chip" key={e} type="button"
                    onClick={() => { setPwd(e); setRevealed(true); }}>{e}</button>
          ))}
        </div>
      </div>

      {error && <div className="card error">{error}</div>}

      {!pwd && !error && (
        <div className="placeholder">
          <div className="ph-icon">⌘</div>
          <p>Saisissez un mot de passe <strong>fictif</strong> pour lancer l'analyse.</p>
          <p className="muted">45 caractéristiques extraites · classification · explication SHAP locale.</p>
        </div>
      )}

      {data && (
        <>
          <div className="grid-top">
            <section className="card card-gauge">
              <h3>Robustesse estimée</h3>
              <Gauge score={data.score} label={data.predicted_label} />
              <div className="conf">
                confiance du modèle <b>{(data.confidence * 100).toFixed(1)} %</b>
              </div>
              <ProbabilityBar probabilities={data.probabilities} />
            </section>

            <section className="card card-xai">
              <h3>Pourquoi cette décision <span className="tag">SHAP</span></h3>
              <p className="sub">
                Contribution de chaque caractéristique à la classe prédite, calculée
                par TreeExplainer sur la forêt entraînée.
              </p>
              <ShapChart items={data.explanation} baseValue={data.base_value} />
            </section>
          </div>

          <div className="grid-mid">
            <section className="card">
              <h3>Profil des caractéristiques</h3>
              <p className="sub">Dix dimensions normalisées — plus la surface est large, plus le profil est favorable.</p>
              <FeatureRadar features={data.features} />
            </section>

            <section className="card card-recs">
              <h3>Recommandations <span className="tag">{data.recommendations.length}</span></h3>
              <Recommendations items={data.recommendations} />
            </section>
          </div>

          <section className="card">
            <h3>Caractéristiques extraites <span className="tag">{Object.keys(data.features).length}</span></h3>
            <p className="sub">Les neuf catégories du cahier des charges.</p>
            <FeatureGrid features={data.features} labels={data.feature_labels}
                         groups={data.feature_groups} />
          </section>
        </>
      )}

      <section className="card models">
        <h3>Comparaison expérimentale des modèles</h3>
        <p className="sub">
          Jeu de test indépendant, GridSearch sur validation croisée stratifiée,
          score d'optimisation F1-macro pour tenir compte du déséquilibre des classes.
        </p>
        <ModelComparison />
      </section>

      <footer>
        <p><b>Limites assumées.</b> Les étiquettes proviennent de l'outil PARS, qui
          agrège des password meters commerciaux largement fondés sur des règles de
          composition. Un score élevé mesure donc d'abord la capacité du modèle à
          reproduire ces meters, pas une résistance réelle à une attaque. L'entropie
          théorique suppose un tirage uniforme : elle majore largement la résistance
          d'une chaîne choisie par un humain.</p>
        <p>{data?.disclaimer}</p>
      </footer>
    </div>
  );
}
