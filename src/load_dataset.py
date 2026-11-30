"""
Chargement et nettoyage du jeu de donnees Kaggle
« Password Strength Classifier Dataset » (bhavikbb).

Origine     : https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset
Contenu     : ~670 000 mots de passe issus de la fuite 000webhost
Etiquetage  : outil PARS (Georgia Tech), qui agrege des password meters commerciaux
Colonnes    : password (str), strength (0 = faible, 1 = moyen, 2 = fort)

ETHIQUE (section 5 du cahier des charges)
-----------------------------------------
Ces mots de passe proviennent d'une fuite reelle. Ils sont utilises ici a des
fins de recherche academique uniquement. Le fichier brut ne doit PAS etre
versionne dans Git ni reproduit en annexe du rapport : seules des statistiques
agregees et des exemples deja largement publies (123456, password...) peuvent
figurer dans les livrables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABELS = ["Faible", "Moyen", "Fort"]


def load_raw(path: Path) -> pd.DataFrame:
    """Lecture tolerante aux defauts connus du fichier.

    Trois pieges, tous presents dans le fichier Kaggle :

    1. Certains mots de passe contiennent une virgule : la ligne a alors trois
       champs au lieu de deux et le parseur C de pandas leve une ParserError.
       on_bad_lines="skip" les ignore (quelques dizaines de lignes sur 670 000).
    2. Les mots de passe litteraux "nan", "NA", "null" sont convertis en NaN
       par defaut : keep_default_na=False l'empeche.
    3. La colonne password doit etre forcee en str, sinon les mots de passe
       purement numeriques (123456) deviennent des entiers et perdent leurs
       zeros de tete.
    """
    df = pd.read_csv(
        path,
        on_bad_lines="skip",          # piege 1
        keep_default_na=False,        # piege 2
        na_values=[],                 # aucune chaine n'est traitee comme manquante
        dtype={"password": str},      # piege 3
        engine="c",
    )
    if "strength" not in df.columns or "password" not in df.columns:
        raise ValueError(f"Colonnes inattendues : {list(df.columns)}")
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()

    df["password"] = df["password"].astype(str)
    df = df[df["password"].str.len() > 0]                  # lignes vides
    n1 = len(df)

    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    df = df.dropna(subset=["strength"])
    df["strength"] = df["strength"].astype(int)
    df = df[df["strength"].isin([0, 1, 2])]                # etiquettes hors domaine
    n2 = len(df)

    # Deduplication AVANT tout decoupage : sans cela un meme mot de passe peut
    # se retrouver a la fois en entrainement et en test (fuite de donnees).
    df = df.drop_duplicates(subset="password")
    n3 = len(df)

    if verbose:
        print(f"[clean] {n0} lignes brutes")
        print(f"[clean] -{n0 - n1} vides        -> {n1}")
        print(f"[clean] -{n1 - n2} etiq. invalides -> {n2}")
        print(f"[clean] -{n2 - n3} doublons     -> {n3}")
    return df.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sous-echantillon stratifie : conserve la distribution des classes.

    670 000 lignes sont inutilisables pour un SVM ou un KNN dans le temps
    imparti. On echantillonne en preservant les proportions d'origine, ce qui
    garde le desequilibre reel du corpus (a analyser, pas a masquer).
    """
    if n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(max(int(round(len(g) * frac)), 1), random_state=seed)
             for _, g in df.groupby("strength")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def describe(df: pd.DataFrame) -> None:
    counts = df["strength"].value_counts().sort_index()
    print("\n[repartition]")
    for k, v in counts.items():
        print(f"  {LABELS[k]:7s} {v:7d}  {v / len(df):6.2%}")
    print(f"  ratio desequilibre max/min : {counts.max() / counts.min():.1f}")
    lens = df["password"].str.len()
    print(f"\n[longueur] min={lens.min()} med={lens.median():.0f} "
          f"moy={lens.mean():.1f} max={lens.max()}")
    print("\n[longueur moyenne par classe]")
    for k, v in df.groupby("strength")["password"].apply(lambda s: s.str.len().mean()).items():
        print(f"  {LABELS[k]:7s} {v:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/data.csv",
                    help="CSV telecharge depuis Kaggle")
    ap.add_argument("--out", default="data/processed/passwords.csv")
    ap.add_argument("-n", type=int, default=80000,
                    help="taille du sous-echantillon (0 = tout garder)")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(
            f"Fichier introuvable : {src}\n"
            "Telechargez-le depuis Kaggle :\n"
            "  kaggle datasets download -d bhavikbb/password-strength-classifier-dataset\n"
            "  unzip password-strength-classifier-dataset.zip -d data/raw/"
        )

    df = clean(load_raw(src))
    if args.n:
        df = stratified_sample(df, args.n)
        print(f"\n[sample] sous-echantillon stratifie : {len(df)} lignes")

    describe(df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.rename(columns={"strength": "label"}).to_csv(out, index=False)
    print(f"\n[ok] -> {out}")


if __name__ == "__main__":
    main()
