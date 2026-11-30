"""
Construction du lexique de reference, ordonne par frequence.

POURQUOI PAS LES DICTIONNAIRES DE ZXCVBN
----------------------------------------
Les etiquettes sont produites par zxcvbn. Utiliser ses propres dictionnaires
comme variables d'entree reviendrait a retro-ingenierer l'oracle : le score
monterait mecaniquement sans qu'aucune information nouvelle sur la robustesse
soit capturee. C'est la meme erreur que celle detectee dans les etiquettes
d'origine, transposee aux variables d'entree.

On utilise donc `wordfreq`, une ressource de linguistique de corpus sans
aucun lien avec l'estimation de mots de passe. Quatre langues, choisies
d'apres la composition observee du corpus 000webhost : anglais, espagnol,
portugais, francais.

    pip install wordfreq
    python src/build_lexicon.py
"""
from __future__ import annotations

from pathlib import Path

from wordfreq import top_n_list

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lexicon" / "lexique.txt"
LANGUES = (("en", 40000), ("es", 30000), ("pt", 20000), ("fr", 20000))
LEN_MIN, LEN_MAX = 4, 20


def main() -> None:
    rang: dict[str, int] = {}
    for langue, n in LANGUES:
        for r, mot in enumerate(top_n_list(langue, n)):
            mot = mot.lower()
            if LEN_MIN <= len(mot) <= LEN_MAX and mot.isalpha() and mot.isascii():
                if mot not in rang or r < rang[mot]:
                    rang[mot] = r          # meilleur rang toutes langues confondues

    ordonne = [m for m, _ in sorted(rang.items(), key=lambda kv: kv[1])]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(ordonne), encoding="utf-8")

    print(f"{len(ordonne)} mots ecrits dans {OUT}")
    print(f"  taille : {OUT.stat().st_size / 1024:.0f} Ko")
    print(f"  les 10 premiers : {ordonne[:10]}")


if __name__ == "__main__":
    main()
