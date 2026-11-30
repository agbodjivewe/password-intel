"""
Etiquetage des mots de passe par un ESTIMATEUR DE NOMBRE DE DEVINETTES
(guess-number estimator), inspire de l'approche zxcvbn / PARS.

Pourquoi ce choix (cf. section 9 du cahier des charges) :
l'etiquette ne doit PAS etre produite par les memes regles que les
caracteristiques utilisees comme entree du modele, sinon le modele
reapprend trivialement ces regles. Ici l'etiquette repose sur un
MODELE D'ATTAQUE (cout de recherche par dictionnaire + motifs clavier +
masques + force brute), conceptuellement distinct des features
syntaxiques de features.py. Le biais residuel est documente au README.

Classes :
    0 = Faible   (log10(guesses) < 6)
    1 = Moyen    (6 <= log10(guesses) < 10)
    2 = Fort     (log10(guesses) >= 10)
"""
from __future__ import annotations

import math
import re
from typing import List, Tuple

LEET = {"@": "a", "4": "a", "3": "e", "1": "l", "!": "i", "0": "o",
        "5": "s", "$": "s", "7": "t", "+": "t", "8": "b", "(": "c"}

KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "azertyuiop", "qsdfghjklm"]
SEQ_ALPHABETS = ["abcdefghijklmnopqrstuvwxyz", "0123456789"]

# Rang approximatif dans un dictionnaire d'attaque (plus petit = plus devine tot)
DICT_RANKS = {
    "password": 1, "123456": 1, "qwerty": 2, "azerty": 2, "admin": 3,
    "iloveyou": 4, "welcome": 5, "monkey": 6, "dragon": 7, "letmein": 8,
    "sunshine": 9, "princess": 10, "football": 12, "shadow": 14, "master": 15,
    "michael": 20, "jennifer": 25, "thomas": 30, "jordan": 35, "hunter": 40,
    "freedom": 50, "whatever": 60, "ninja": 70, "mustang": 80, "secret": 90,
    "soleil": 120, "bonjour": 130, "chocolat": 150, "maroc": 200,
    "casablanca": 300, "paris": 220, "summer": 160, "winter": 170,
    "love": 15, "god": 45, "sex": 55, "money": 65, "batman": 75,
    "superman": 85, "trustno1": 95, "root": 11, "user": 13, "login": 17,
    "test": 19, "guest": 21, "oracle": 110, "google": 140, "facebook": 180,
}
DICT_SIZE = 20_000           # taille supposee du dictionnaire d'attaque
BRUTEFORCE_RATES = {"lower": 26, "upper": 26, "digit": 10, "special": 33}


def _unleet(s: str) -> Tuple[str, int]:
    out, n = [], 0
    for ch in s:
        if ch in LEET:
            out.append(LEET[ch])
            n += 1
        else:
            out.append(ch)
    return "".join(out), n


def _dict_match_cost(token: str) -> float | None:
    """Cout de devinette si `token` correspond a une entree de dictionnaire."""
    low = token.lower()
    unleeted, n_leet = _unleet(low)
    for cand, extra in ((low, 0), (unleeted, n_leet)):
        if cand in DICT_RANKS:
            cost = DICT_RANKS[cand]
            cost *= 2 ** min(n_leet, 4) if extra else 1       # variantes leet
            if token != token.lower():
                cost *= 2 if token.istitle() else 2 ** min(len(token), 6)
            return float(cost)
        # correspondance partielle : base connue + suffixe
        for base, rank in DICT_RANKS.items():
            if cand.startswith(base) and len(base) >= 4:
                suffix = token[len(base):]
                return float(rank) * max(_bruteforce_cost(suffix), 1.0)
    return None


def _sequence_cost(token: str) -> float | None:
    low = token.lower()
    for alpha in SEQ_ALPHABETS + KEYBOARD_ROWS:
        for seq in (alpha, alpha[::-1]):
            if len(low) >= 3 and low in seq:
                return float(len(alpha) * 2 * len(low))
    return None


def _repeat_cost(token: str) -> float | None:
    for size in range(1, len(token) // 2 + 1):
        if len(token) % size == 0 and token[:size] * (len(token) // size) == token:
            return max(_bruteforce_cost(token[:size]), 1.0) * (len(token) // size)
    return None


def _bruteforce_cost(token: str) -> float:
    if not token:
        return 1.0
    space = 0
    if re.search(r"[a-z]", token):
        space += BRUTEFORCE_RATES["lower"]
    if re.search(r"[A-Z]", token):
        space += BRUTEFORCE_RATES["upper"]
    if re.search(r"\d", token):
        space += BRUTEFORCE_RATES["digit"]
    if re.search(r"[^A-Za-z0-9]", token):
        space += BRUTEFORCE_RATES["special"]
    return float(max(space, 2)) ** len(token)


def _token_cost(token: str) -> float:
    """Cout minimal parmi les differentes strategies d'attaque."""
    candidates = [_bruteforce_cost(token)]
    for fn in (_dict_match_cost, _sequence_cost, _repeat_cost):
        c = fn(token)
        if c is not None:
            candidates.append(c)
    # date / annee
    if re.fullmatch(r"(19|20)\d{2}", token):
        candidates.append(130.0)
    elif re.fullmatch(r"\d{1,4}", token):
        candidates.append(float(10 ** len(token)))
    return min(candidates)


def _segment(password: str) -> List[str]:
    """Decoupe naive en segments homogenes (lettres / chiffres / symboles)."""
    return re.findall(r"[A-Za-z]+|\d+|[^A-Za-z0-9]+", password) or [password]


def estimate_guesses(password: str) -> float:
    """Nombre estime de devinettes necessaires (modele d'attaque)."""
    if not password:
        return 1.0
    segments = _segment(password)
    total = 1.0
    for seg in segments:
        total *= max(_token_cost(seg), 1.0)
    # penalite de composition : plus il y a de segments, plus l'attaquant
    # doit explorer de combinaisons de regles
    total *= math.factorial(min(len(segments), 6))
    # un mot de passe entier present au dictionnaire court-circuite tout
    whole = _dict_match_cost(password)
    if whole is not None:
        total = min(total, whole)
    return max(total, 1.0)


def log10_guesses(password: str) -> float:
    return math.log10(estimate_guesses(password))


def label(password: str) -> int:
    g = log10_guesses(password)
    if g < 6:
        return 0
    if g < 10:
        return 1
    return 2


LABEL_NAMES = {0: "Faible", 1: "Moyen", 2: "Fort"}

if __name__ == "__main__":
    tests = ["123456", "password", "Password1", "azerty123", "Soleil2024!",
             "Tr0ub4dour&3", "k7#Qv!mZ2rLp9Xw", "correcthorsebatterystaple",
             "aaaaaa", "qwertyuiop", "Jada2026", "x9$Lm"]
    for t in tests:
        print(f"{t:28s} log10(guesses)={log10_guesses(t):6.2f}  -> {LABEL_NAMES[label(t)]}")
