"""
Moteur de recommandations (section 8 du cahier des charges).

Les conseils sont generaux et derives des faiblesses détectées dans les
caracteristiques extraites. Aucun mot de passe n'est stocke ni journalise.
"""
from __future__ import annotations

from typing import Dict, List

Rec = Dict[str, str]


def _rec(sev: str, title: str, detail: str, gain: str) -> Rec:
    return {"severity": sev, "title": title, "detail": detail, "gain": gain}


def recommend(feats: Dict[str, float], predicted: int) -> List[Rec]:
    out: List[Rec] = []
    L = feats["length"]

    if L < 8:
        out.append(_rec("critique", "Allonger fortement",
                        f"{L:.0f} caractères seulement. En dessous de 8, une attaque "
                        "hors ligne par force brute aboutit en quelques minutes.",
                        "Viser 14 caractères minimum."))
    elif L < 12:
        out.append(_rec("eleve", "Allonger",
                        f"{L:.0f} caractères. La longueur est le facteur le plus "
                        "déterminant, bien avant la présence de symboles.",
                        "Chaque caractère ajoute multiplie l'effort de l'attaquant."))
    elif L < 16:
        out.append(_rec("faible", "Longueur correcte",
                        f"{L:.0f} caractères. Passer à 16+ offre une marge "
                        "confortable face à l'évolution du matériel.", "Marge de sécurité."))

    coverage = feats["dict_coverage_ratio"]
    if feats["n_common_bases"] >= 2:
        out.append(_rec("critique", "Assemblage de mots courants",
                        f"{feats['n_common_bases']:.0f} bases lexicales connues couvrent "
                        f"{coverage:.0%} des lettres. Concaténer des mots faibles n'en fait "
                        "pas un mot de passe fort : l'attaquant les combine aussi.",
                        "Une suite de mots n'est sûre que si les mots sont tirés au hasard."))
    elif feats["common_base_hit"]:
        out.append(_rec("critique", "Base lexicale connue",
                        f"Un mot de dictionnaire couvre {coverage:.0%} des lettres. Les "
                        "attaques par dictionnaire testent ces bases en priorité.",
                        "Préférer des mots sans lien avec un lexique courant."))

    if feats["looks_like_word_year"] or feats["ends_with_year"]:
        out.append(_rec("eleve", "Structure mot + année",
                        "Le patron mot suivi d'une année est l'un des plus exploités "
                        "par les règles de mutation (hashcat, John the Ripper).",
                        "Supprimer la date en suffixe."))

    if feats["max_digit_sequence"] >= 3 or feats["max_alpha_sequence"] >= 3:
        out.append(_rec("eleve", "Séquence prévisible",
                        "Une suite croissante ou décroissante a été détectée "
                        "(type 123456 ou abcdef).",
                        "Casser la séquence."))

    if feats["max_keyboard_run"] >= 4:
        out.append(_rec("eleve", "Motif clavier",
                        "Une suite de touches adjacentes a été détectée "
                        "(type azerty ou qwerty).",
                        "Éviter les trajets de clavier."))

    if feats["has_triple_repeat"] or feats["repeated_block_len"]:
        out.append(_rec("moyen", "Répétition excessive",
                        "Des caractères ou un bloc entier se répètent, ce qui réduit "
                        "l'espace de recherche réel bien en dessous de la longueur apparente.",
                        "Diversifier les caractères."))

    if feats["n_char_classes"] <= 2:
        out.append(_rec("moyen", "Diversité de classes insuffisante",
                        f"{feats['n_char_classes']:.0f} classe(s) de caractères sur 4 "
                        "(minuscules, majuscules, chiffres, symboles).",
                        "Mélanger au moins trois classes."))

    if feats["unique_ratio"] < 0.6 and L >= 6:
        out.append(_rec("moyen", "Faible diversité interne",
                        f"Seulement {feats['n_unique']:.0f} caractères distincts sur "
                        f"{L:.0f}.", "Augmenter la variété."))

    if feats["has_leet"] and feats["common_base_hit"]:
        out.append(_rec("eleve", "Substitutions leet inefficaces",
                        "Remplacer a par @ ou e par 3 est intégré depuis longtemps aux "
                        "dictionnaires d'attaque : le gain réel est marginal.",
                        "La longueur protège mieux que la substitution."))

    if predicted == 2 and not out:
        out.append(_rec("info", "Aucune faiblesse structurelle détectée",
                        "Le modele ne reconnaît ni motif courant, ni séquence, ni "
                        "répétition. Cette estimation reste limitée à ce que le "
                        "modèle a appris.",
                        "Utiliser un gestionnaire de mots de passe et l'authentification "
                        "multifacteur."))

    order = {"critique": 0, "eleve": 1, "moyen": 2, "faible": 3, "info": 4}
    out.sort(key=lambda r: order[r["severity"]])
    return out
