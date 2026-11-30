"""
Figures du rapport (phase 3 du cahier des charges).

Lit data/processed/passwords.csv, produit six figures dans reports/figures/.
La courbe d'apprentissage est produite a part par make_learning_curve.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_batch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LABELS = ["Faible", "Moyen", "Fort"]
PALETTE = {"Faible": "#f43f5e", "Moyen": "#f59e0b", "Fort": "#10b981"}
N_MAX = 60000          # echantillon pour les figures, suffisant et rapide

plt.rcParams.update({
    "figure.facecolor": "#0b0d14", "axes.facecolor": "#0b0d14",
    "savefig.facecolor": "#0b0d14", "text.color": "#e8eaf2",
    "axes.labelcolor": "#b6bdd0", "xtick.color": "#8891a8", "ytick.color": "#8891a8",
    "axes.edgecolor": "#2a2f42", "grid.color": "#1c2030", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 130,
})


def save(fig, nom):
    fig.tight_layout()
    fig.savefig(FIG / nom, bbox_inches="tight")
    plt.close(fig)
    print("  ->", nom)


def main() -> None:
    brut = pd.read_csv(ROOT / "data/processed/passwords.csv", keep_default_na=False,
                       na_values=[], dtype={"password": str}).drop_duplicates("password")
    print(f"[data] {len(brut)} mots de passe")

    df = brut.sample(min(N_MAX, len(brut)), random_state=42).reset_index(drop=True)
    df["classe"] = df.label.map(dict(enumerate(LABELS)))
    df["L"] = df.password.str.len()
    X = extract_batch(df.password.tolist())
    data = pd.concat([df[["classe", "label", "log10_guesses", "L"]], X], axis=1)

    # 1. Repartition des classes
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    c = df.classe.value_counts().reindex(LABELS)
    ax.bar(c.index, c.values, color=[PALETTE[k] for k in c.index], width=.62)
    for i, v in enumerate(c.values):
        ax.text(i, v + max(c) * .01, f"{v:,}".replace(",", " ") +
                f"\n{v / len(df):.1%}", ha="center", fontsize=9, color="#b6bdd0")
    ax.set_title("Répartition des classes (étiquetage zxcvbn)")
    ax.set_ylabel("effectif"); ax.set_ylim(0, max(c) * 1.18)
    ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "01_distribution_classes.png")

    # 2. Longueur par classe
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sns.violinplot(data=data[data.L <= 30], x="classe", y="L", order=LABELS,
                   hue="classe", palette=PALETTE, legend=False, cut=0,
                   inner="quartile", ax=ax)
    ax.set_title("Longueur selon la classe — les distributions se recouvrent")
    ax.set_xlabel(""); ax.set_ylabel("caractères")
    ax.grid(axis="y", alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "02_longueur_par_classe.png")

    # 3. Entropie theorique vs devinettes estimees
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    s = data.sample(min(8000, len(data)), random_state=42)
    for lab in LABELS:
        sub = s[s.classe == lab]
        ax.scatter(sub.entropy_theoretical, sub.log10_guesses, s=5, alpha=.35,
                   color=PALETTE[lab], label=lab, edgecolors="none")
    ax.set_xlabel("entropie théorique  n·log₂(|alphabet|)")
    ax.set_ylabel("log₁₀(devinettes) estimé par zxcvbn")
    ax.set_title("L'entropie théorique surestime massivement la résistance")
    ax.axline((0, 0), slope=1, color="#64748b", ls="--", lw=1, label="y = x")
    leg = ax.legend(markerscale=3, frameon=False)
    for t in leg.get_texts():
        t.set_color("#b6bdd0")
    ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "03_entropie_vs_devinettes.png")

    # 4. Correlations
    keep = ["L", "n_unique", "unique_ratio", "charset_size", "n_char_classes",
            "entropy_theoretical", "entropy_shannon", "n_digits", "n_special",
            "repetition_ratio", "max_digit_sequence", "max_keyboard_run",
            "lex_coverage", "lex_best_rank", "lex_max_base_len", "digit_suffix_len"]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    sns.heatmap(data[keep].corr(), cmap="RdBu_r", center=0, square=True,
                linewidths=.4, linecolor="#0b0d14", cbar_kws={"shrink": .75}, ax=ax)
    ax.set_title("Corrélations entre caractéristiques")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    save(fig, "04_correlations.png")

    # 5. LA figure : les etiquettes d'origine ne regardent que la longueur
    if "pars_label" in brut.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
        sous = brut[brut.password.str.len().between(1, 24)].copy()
        sous["L"] = sous.password.str.len()
        for ax, col, titre in ((axes[0], "pars_label", "Étiquettes d'origine (PARS)"),
                               (axes[1], "label", "Étiquettes recalculées (zxcvbn)")):
            part = (pd.crosstab(sous.L, sous[col], normalize="index") * 100)
            bas = np.zeros(len(part))
            for k, lab in enumerate(LABELS):
                if k in part.columns:
                    ax.bar(part.index, part[k], bottom=bas, color=PALETTE[lab],
                           width=.92, label=lab)
                    bas += part[k].values
            ax.set_title(titre); ax.set_xlabel("longueur du mot de passe")
            ax.set_xlim(.4, 24.6); ax.set_ylim(0, 100)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("% de la classe")
        axes[0].text(12.5, 50, "fonction\ndéterministe\nde la longueur", ha="center",
                     va="center", fontsize=10, color="#0b0d14", fontweight="bold")
        leg = axes[1].legend(frameon=False, ncols=3, loc="lower center",
                             bbox_to_anchor=(.5, -.42))
        for t in leg.get_texts():
            t.set_color("#b6bdd0")
        fig.suptitle("Les étiquettes du jeu de données ne regardent que la longueur",
                     color="#e8eaf2", fontweight="bold", fontsize=12.5)
        save(fig, "05_pars_vs_zxcvbn.png")

    # 6. Importance globale
    import joblib
    chemin = ROOT / "models/model.pkl"
    b = joblib.load(chemin)
    if not hasattr(b["model"], "feature_importances_"):
        b = joblib.load(ROOT / "models/model_rf.pkl")
    imp = pd.Series(b["model"].feature_importances_, index=b["features"]).nlargest(15)[::-1]
    couleurs = ["#22d3ee" if n.startswith("lex_") else "#818cf8" for n in imp.index]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.barh(imp.index, imp.values, color=couleurs, height=.68)
    ax.set_title("Importance globale — en cyan, les caractéristiques lexicales ajoutées")
    ax.set_xlabel("réduction moyenne d'impureté"); ax.tick_params(labelsize=8.5)
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "06_importance_globale.png")

    print(f"\n{len(list(FIG.glob('*.png')))} figures dans reports/figures/")


if __name__ == "__main__":
    main()
