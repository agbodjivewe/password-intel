"""
Ré-étiquetage du corpus Kaggle avec zxcvbn (Wheeler, USENIX Security 2016).

POURQUOI
--------
Les étiquettes `strength` fournies avec le jeu de données Kaggle sont une
fonction DÉTERMINISTE de la longueur :

    longueur <= 7        -> 0 (faible)
    8 <= longueur <= 13  -> 1 (moyen)
    longueur >= 14       -> 2 (fort)

Vérifié sur les 669 640 lignes du fichier : 0 exception. Un modèle entraîné
sur ces étiquettes n'apprend rien d'autre qu'un seuil sur la longueur, et une
exactitude de 99 % ne mesure aucune robustesse réelle.

On conserve les mots de passe (données réelles, fuite 000webhost) et on
remplace les étiquettes par une estimation du nombre de devinettes produite
par zxcvbn, estimateur publié et indépendant des caractéristiques
syntaxiques de features.py.

    classe 0 (Faible) : log10(devinettes) < 6
    classe 1 (Moyen)  : 6 <= log10 < 10
    classe 2 (Fort)   : log10 >= 10

La colonne `pars_label` est conservée : elle alimente la section du rapport
qui compare les deux étiquetages.

    pip install zxcvbn
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from zxcvbn import zxcvbn

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Faible", "Moyen", "Fort"]


ZXCVBN_MAX_LEN = 72   # zxcvbn lève ValueError au-delà


def log10_guesses(password: str) -> float | None:
    """Renvoie None si zxcvbn ne peut pas évaluer la chaîne.

    zxcvbn refuse les mots de passe de plus de 72 caractères. Retourner 0.0
    dans ce cas les étiquetterait « Faible » — l'inverse de la vérité. On
    renvoie None et ces lignes sont écartées du corpus, en le signalant.
    """
    try:
        return math.log10(max(zxcvbn(password)["guesses"], 1))
    except Exception:
        return None


def to_class(g: float) -> int:
    if g < 6:
        return 0
    if g < 10:
        return 1
    return 2


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, on_bad_lines="skip", keep_default_na=False,
                     na_values=[], dtype={"password": str}, engine="c")
    df["password"] = df["password"].astype(str)
    df = df[df["password"].str.len() > 0]
    df = df.drop_duplicates(subset="password")
    return df.reset_index(drop=True)


def audit_pars(df: pd.DataFrame) -> None:
    """Quantifie la règle de longueur sous-jacente aux étiquettes d'origine."""
    L = df["password"].str.len()
    regle = pd.cut(L, bins=[-1, 7, 13, 10 ** 9], labels=[0, 1, 2]).astype(int)
    accord = (regle == df["strength"]).mean()
    print(f"[audit] la règle longueur<=7 / 8-13 / >=14 reproduit "
          f"{accord:.4%} des étiquettes PARS "
          f"({(regle != df['strength']).sum()} exceptions sur {len(df)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/raw/data.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/passwords.csv"))
    ap.add_argument("-n", type=int, default=60000,
                    help="taille de l'échantillon à ré-étiqueter (0 = tout)")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f"Fichier introuvable : {src}")

    df = load_raw(src)
    print(f"[data] {len(df)} mots de passe uniques")
    audit_pars(df)

    if args.n and args.n < len(df):
        df = df.sample(args.n, random_state=42).reset_index(drop=True)
        print(f"[data] échantillon aléatoire : {len(df)} lignes")

    print("[zxcvbn] estimation en cours...")
    
    df["log10_guesses"] = [log10_guesses(p) for p in df["password"]]

    echecs = df["log10_guesses"].isna().sum()
    if echecs:
        trop_longs = (df["password"].str.len() > ZXCVBN_MAX_LEN).sum()
        print(f"[zxcvbn] {echecs} chaîne(s) non évaluable(s), écartées "
              f"(dont {trop_longs} de plus de {ZXCVBN_MAX_LEN} caractères)")
        df = df[df["log10_guesses"].notna()].reset_index(drop=True)

    df["label"] = df["log10_guesses"].map(to_class)
    df = df.rename(columns={"strength": "pars_label"})

    print("\n[répartition] nouvelles étiquettes")
    c = df["label"].value_counts().sort_index()
    for k, v in c.items():
        print(f"  {LABELS[k]:7s} {v:7d}  {v / len(df):6.2%}")
    print(f"  ratio déséquilibre max/min : {c.max() / c.min():.1f}")
    print(f"\n[comparaison] accord avec les étiquettes PARS : "
          f"{(df['label'] == df['pars_label']).mean():.2%}")
    print("\n[longueur] min / max par classe — le chevauchement prouve que la")
    print("           tâche n'est plus un simple seuil sur la longueur")
    print(df.assign(L=df.password.str.len()).groupby("label").L
            .agg(["min", "max", "mean"]).round(1)
            .rename({i: LABELS[i] for i in range(3)}).to_string())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["password", "label", "log10_guesses", "pars_label"]].to_csv(out, index=False)
    print(f"\n[ok] -> {out}")


if __name__ == "__main__":
    main()