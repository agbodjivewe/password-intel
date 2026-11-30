"""
Courbe d'apprentissage : combien de donnees faut-il reellement ?

Repond a la question « pourquoi ne pas entrainer sur tout le corpus ? ».
Le jeu de test est FIXE et retire du corpus avant tout echantillonnage, de
sorte que les tailles se comparent a egalite.

Produit reports/figures/07_courbe_apprentissage.png et le CSV des mesures.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_batch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
TAILLES = (2000, 5000, 15000, 30000, 60000, 150000, 400000)
N_TEST = 40000
SEED = 42

plt.rcParams.update({
    "figure.facecolor": "#0b0d14", "axes.facecolor": "#0b0d14",
    "savefig.facecolor": "#0b0d14", "text.color": "#e8eaf2",
    "axes.labelcolor": "#b6bdd0", "xtick.color": "#8891a8",
    "ytick.color": "#8891a8", "axes.edgecolor": "#2a2f42",
    "grid.color": "#1c2030", "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "figure.dpi": 130,
})


def main() -> None:
    df = pd.read_csv(ROOT / "data/processed/passwords.csv", keep_default_na=False,
                     na_values=[], dtype={"password": str}).drop_duplicates("password")

    test = df.sample(N_TEST, random_state=7)     # fige avant tout echantillonnage
    reste = df.drop(test.index)
    X_te = extract_batch(test.password.tolist())
    y_te = test.label.to_numpy()

    lignes = []
    for n in TAILLES:
        if n > len(reste):
            break
        d = reste.sample(n, random_state=SEED)
        X = extract_batch(d.password.tolist())
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED, class_weight="balanced_subsample")
        t0 = time.perf_counter()
        m.fit(X, d.label.to_numpy())
        fit = time.perf_counter() - t0
        p = m.predict(X_te)
        lignes.append({"n": n,
                       "f1_macro": f1_score(y_te, p, average="macro"),
                       "accuracy": accuracy_score(y_te, p),
                       "fit_s": fit})
        print(f"  n={n:7d}  F1-macro={lignes[-1]['f1_macro']:.4f}  fit={fit:6.1f}s")

    r = pd.DataFrame(lignes)
    FIG.mkdir(parents=True, exist_ok=True)
    r.to_csv(ROOT / "reports" / "courbe_apprentissage.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(r.n, r.f1_macro, "o-", color="#818cf8", lw=2, ms=6, label="F1-macro")
    ax1.set_xscale("log")
    ax1.set_xlabel("taille du jeu d'entraînement (échelle log)")
    ax1.set_ylabel("F1-macro", color="#818cf8")
    ax1.grid(alpha=.25)
    ax1.spines[["top"]].set_visible(False)

    ax2 = ax1.twinx()
    ax2.plot(r.n, r.fit_s, "s--", color="#f59e0b", lw=1.5, ms=5, label="temps d'un fit")
    ax2.set_ylabel("secondes par entraînement", color="#f59e0b")
    ax2.spines[["top"]].set_visible(False)

    ref = r[r.n == 30000]
    if not ref.empty:
        ax1.axvline(30000, color="#64748b", ls=":", lw=1)
        ymax = r.f1_macro.max()
        ax1.annotate("échantillon retenu\npour le GridSearch",
                     xy=(30000, ref.f1_macro.iloc[0]),
                     xytext=(2600, ymax - .002), fontsize=9, color="#b6bdd0",
                     va="top",
                     arrowprops=dict(arrowstyle="->", color="#64748b", lw=1,
                                     connectionstyle="arc3,rad=-0.2"))

    gain = r.f1_macro.iloc[-1] - ref.f1_macro.iloc[0] if not ref.empty else 0
    ax1.set_title(f"Le gain plafonne : +{gain:.4f} de F1-macro pour 13× plus de données")
    fig.tight_layout()
    fig.savefig(FIG / "07_courbe_apprentissage.png", bbox_inches="tight")
    print(f"\n-> {FIG / '07_courbe_apprentissage.png'}")


if __name__ == "__main__":
    main()
