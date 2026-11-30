"""
Analyse des erreurs du modele retenu.

Produit les chiffres de la section « Analyse des erreurs » du rapport :
repartition des confusions, part des erreurs imputable aux seuils
d'etiquetage, et echantillon des erreurs eloignees des seuils — celles qui
revelent une information manquante dans les caracteristiques.

    python src/error_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_batch

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Faible", "Moyen", "Fort"]
SEUILS = (6.0, 10.0)
SEED = 42
SAMPLE = 30000          # doit valoir le --sample utilise pour train.py


def _entraine_sur_tout() -> bool:
    """model.pkl vient-il du reentrainement sur le corpus complet ?

    C'est decisif : si oui, rejouer le decoupage de l'echantillon mettrait
    dans le « test » des mots de passe que le modele a vus a l'entrainement,
    et le taux d'erreur affiche serait flatteur et faux.
    """
    chemin = ROOT / "models" / "metrics.json"
    if not chemin.exists():
        return False
    return json.loads(chemin.read_text(encoding="utf-8")).get("final_corpus_complet") is not None


def main() -> None:
    df = pd.read_csv(ROOT / "data/processed/passwords.csv",
                     keep_default_na=False, na_values=[], dtype={"password": str})
    df = df.drop_duplicates("password")

    # On rejoue EXACTEMENT le decoupage utilise pour entrainer model.pkl,
    # sinon les erreurs analysees ne sont pas celles du modele sauvegarde.
    corpus_complet = _entraine_sur_tout()
    if corpus_complet:
        print("[split] model.pkl vient du corpus complet : "
              "analyse sur son jeu de test (20 % de tout le corpus)")
    else:
        print(f"[split] model.pkl vient de l'echantillon : analyse sur ses {SAMPLE} lignes")
        frac = SAMPLE / len(df)
        parts = [g.sample(max(int(round(len(g) * frac)), 1), random_state=SEED)
                 for _, g in df.groupby("label")]
        df = pd.concat(parts).sample(frac=1.0, random_state=SEED)
    df = df.reset_index(drop=True)

    X = extract_batch(df.password.tolist())
    y = df.label.to_numpy()
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                        random_state=SEED)

    bundle = joblib.load(ROOT / "models/model.pkl")
    if bundle["features"] != list(X.columns):
        raise SystemExit("Modele obsolete : les caracteristiques ont change, "
                         "relancez train.py")
    pred = bundle["model"].predict(X_te)

    mask = pred != y_te
    err = pd.DataFrame({
        "password": df.loc[X_te.index[mask], "password"].to_numpy(),
        "reel": [LABELS[i] for i in y_te[mask]],
        "predit": [LABELS[i] for i in pred[mask]],
        "g10": df.loc[X_te.index[mask], "log10_guesses"].round(2).to_numpy(),
    })

    print(f"modele : {bundle['name']}")
    print(f"{len(err)} erreurs sur {len(y_te)} predictions "
          f"({len(err) / len(y_te):.2%})\n")

    print("repartition des confusions")
    print(err.groupby(["reel", "predit"]).size()
             .sort_values(ascending=False).to_string())

    extremes = len(err[((err.reel == "Faible") & (err.predit == "Fort")) |
                       ((err.reel == "Fort") & (err.predit == "Faible"))])
    print(f"\nconfusions entre classes extremes : {extremes} "
          f"({extremes / len(err):.1%} des erreurs)")

    dist = np.array([min(abs(v - s) for s in SEUILS) for v in err.g10])
    print("\npart imputable aux seuils d'etiquetage")
    print(f"  mediane de la distance au seuil : {np.median(dist):.2f} decade")
    print(f"  erreurs a moins de 0,5 decade   : {np.mean(dist < 0.5):.1%}")
    print(f"  erreurs a moins de 1 decade     : {np.mean(dist < 1.0):.1%}")

    print("\nerreurs COLLEES a un seuil (artefacts de discretisation)")
    print(err.assign(d=dist).nsmallest(10, "d")
             .drop(columns="d").to_string(index=False))

    print("\nerreurs ELOIGNEES des seuils (information manquante)")
    print(err.assign(d=dist).nlargest(14, "d")
             .drop(columns="d").to_string(index=False))


if __name__ == "__main__":
    main()
