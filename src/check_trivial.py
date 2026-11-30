"""
Le modèle apprend-il, ou reproduit-il une règle ?

Compare le pouvoir prédictif de variables LUDS seules à celui des 45
caractéristiques, sur LES DEUX étiquetages présents dans le corpus traité :

  - pars_label : les étiquettes livrées avec le jeu de données Kaggle
  - label      : les étiquettes recalculées par zxcvbn (src/relabel.py)

C'est ce script qui produit le tableau de la section Résultats du rapport.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_batch

ROOT = Path(__file__).resolve().parent.parent
N = 15000
SEED = 42

df = pd.read_csv(ROOT / "data/processed/passwords.csv",
                 keep_default_na=False, na_values=[], dtype={"password": str})
df = df.drop_duplicates("password")
if len(df) > N:
    df = df.sample(N, random_state=SEED)
X = extract_batch(df.password.tolist())

TESTS = {
    "longueur seule":            ["length"],
    "entropie théorique seule":  ["entropy_theoretical"],
    "LUDS (longueur + classes)": ["length", "n_char_classes"],
    "LUDS étendu":               ["length", "n_char_classes", "n_digits",
                                  "n_upper", "n_special"],
    "les 45 caractéristiques":   list(X.columns),
}

cibles = {"zxcvbn": "label"}
if "pars_label" in df.columns:
    cibles = {"PARS (origine)": "pars_label", "zxcvbn (recalculé)": "label"}

print(f"{len(df)} mots de passe · arbre de profondeur 3 · F1-macro en CV 3 plis\n")
largeur = max(len(k) for k in TESTS) + 2
entete = "  " + "variables".ljust(largeur) + "".join(f"{c:>22s}" for c in cibles)
print(entete)
print("  " + "-" * (len(entete) - 2))

for nom, cols in TESTS.items():
    ligne = "  " + nom.ljust(largeur)
    for col in cibles.values():
        s = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                            X[cols], df[col].to_numpy(), cv=3, scoring="f1_macro").mean()
        ligne += f"{s:>22.4f}"
    print(ligne)

ligne = "  " + "Random Forest (45)".ljust(largeur)
for col in cibles.values():
    s = cross_val_score(
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                               class_weight="balanced_subsample"),
        X, df[col].to_numpy(), cv=3, scoring="f1_macro").mean()
    ligne += f"{s:>22.4f}"
print(ligne)

print("\nLecture : si une colonne affiche ~1,00 dès la longueur seule, ses")
print("étiquettes sont une règle déguisée et aucun apprentissage n'a lieu.")