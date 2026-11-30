"""
Extraction des caracteristiques syntaxiques et statistiques d'un mot de passe.
Couvre les 9 categories du cahier des charges (section 3.1).

IMPORTANT : ce module ne doit JAMAIS journaliser ni persister la chaine recue.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------- constantes

LOWER = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "azertyuiop", "qsdfghjklm"]

LEET_MAP = {"@": "a", "4": "a", "8": "b", "(": "c", "3": "e", "6": "g",
            "1": "l", "!": "i", "0": "o", "5": "s", "$": "s", "7": "t", "+": "t"}

# Petit lexique de bases courantes (volontairement compact : les labels
# viennent d'un estimateur externe, pas de cette liste).
COMMON_BASES = {
    "password", "passwd", "motdepasse", "admin", "administrator", "root", "user",
    "login", "welcome", "qwerty", "azerty", "letmein", "iloveyou", "love",
    "dragon", "monkey", "sunshine", "princess", "football", "baseball", "soccer",
    "master", "shadow", "superman", "batman", "michael", "jennifer", "thomas",
    "jordan", "hunter", "trustno", "freedom", "whatever", "ninja", "mustang",
    "secret", "google", "facebook", "casablanca", "maroc", "paris", "summer",
    "winter", "chocolat", "bonjour", "soleil",
}

FEATURE_ORDER: List[str] = [
    # Longueur
    "length",
    # Complexite
    "n_upper", "n_lower", "upper_ratio", "has_upper", "has_lower",
    # Numerique
    "n_digits", "digit_ratio", "has_digit",
    # Symboles
    "n_special", "special_ratio", "n_special_distinct", "has_special",
    # Diversite
    "n_unique", "unique_ratio", "charset_size", "n_char_classes",
    # Entropie
    "entropy_theoretical", "entropy_shannon", "entropy_per_char",
    # Repetition
    "max_char_freq", "max_consecutive_repeat", "has_triple_repeat",
    "repeated_block_len", "repetition_ratio",
    # Sequences
    "max_alpha_sequence", "max_digit_sequence", "max_keyboard_run",
    # Structure
    "n_class_transitions", "alpha_prefix_len", "digit_suffix_len",
    "ends_with_year", "ends_with_digits", "ends_with_special",
    "n_leet_substitutions", "has_leet",
    # Previsibilite
    "common_base_hit", "n_common_bases", "dict_coverage_ratio", "max_base_len",
    "stripped_len", "vowel_ratio",
    "is_all_lower_alpha", "is_all_digits", "looks_like_word_year",
    # Previsibilite lexicale (lexique externe, cf. build_lexicon.py)
    "lex_n_bases", "lex_coverage", "lex_max_base_len", "lex_best_rank",
    "lex_reversed_hit",
]


# ---------------------------------------------------------------- utilitaires

def _charset_size(p: str) -> int:
    size = 0
    if re.search(r"[a-z]", p):
        size += 26
    if re.search(r"[A-Z]", p):
        size += 26
    if re.search(r"\d", p):
        size += 10
    if re.search(r"[^A-Za-z0-9]", p):
        size += 33
    return max(size, 1)


def _shannon(p: str) -> float:
    """Entropie de Shannon empirique sur la distribution des caracteres."""
    if not p:
        return 0.0
    counts = Counter(p)
    n = len(p)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _max_run_in(p: str, alphabet: str) -> int:
    """Plus longue sous-chaine croissante ou decroissante dans `alphabet`."""
    low = p.lower()
    best = 0
    i = 0
    while i < len(low):
        if low[i] not in alphabet:
            i += 1
            continue
        for direction in (1, -1):
            run = 1
            idx = alphabet.index(low[i])
            j = i + 1
            while j < len(low) and low[j] in alphabet:
                nxt = alphabet.index(low[j])
                if nxt - idx == direction:
                    run += 1
                    idx = nxt
                    j += 1
                else:
                    break
            best = max(best, run)
        i += 1
    return best if best > 1 else 0


def _max_keyboard_run(p: str) -> int:
    return max((_max_run_in(p, row) for row in KEYBOARD_ROWS), default=0)


def _max_consecutive_repeat(p: str) -> int:
    best, run = (1, 1) if p else (0, 0)
    for i in range(1, len(p)):
        run = run + 1 if p[i] == p[i - 1] else 1
        best = max(best, run)
    return best


def _repeated_block_len(p: str) -> int:
    """Plus grand bloc b tel que p soit (approximativement) b repete."""
    n = len(p)
    for size in range(1, n // 2 + 1):
        if n % size:
            continue
        block = p[:size]
        if block * (n // size) == p:
            return size
    return 0


def _count_leet(p: str) -> int:
    has_alpha = bool(re.search(r"[A-Za-z]", p))
    return sum(1 for ch in p if ch in LEET_MAP) if has_alpha else 0


def _dict_coverage(stripped: str) -> tuple[int, int, int]:
    """Couverture du mot de passe par des bases lexicales connues.

    Motive par l'analyse d'erreurs : un indicateur binaire ne distingue pas
    « soleil » de « azerty-admin », alors que le second concatene DEUX bases
    connues et reste donc tres faible malgre sa longueur. On mesure donc
    combien de bases distinctes apparaissent, quelle part des lettres elles
    couvrent, et la longueur de la plus longue.
    """
    if not stripped:
        return 0, 0, 0
    hits = sorted((b for b in COMMON_BASES if b in stripped), key=len, reverse=True)
    covered = [False] * len(stripped)
    n_bases, longest = 0, 0
    for base in hits:
        start = stripped.find(base)
        while start != -1:
            if not any(covered[start:start + len(base)]):
                for i in range(start, start + len(base)):
                    covered[i] = True
                n_bases += 1
                longest = max(longest, len(base))
            start = stripped.find(base, start + 1)
    return n_bases, sum(covered), longest


# --------------------------------------------------------------- lexique

_LEXIQUE_PATH = Path(__file__).resolve().parent.parent / "data" / "lexicon" / "lexique.txt"
_WORD_MAX = 20


def _charger_lexique() -> Dict[str, int]:
    """Mot -> rang de frequence. Vide si le fichier n'a pas ete genere."""
    if not _LEXIQUE_PATH.exists():
        return {}
    mots = _LEXIQUE_PATH.read_text(encoding="utf-8").split("\n")
    return {m: i for i, m in enumerate(mots) if m}


LEXIQUE: Dict[str, int] = _charger_lexique()
LEXIQUE_N = max(len(LEXIQUE), 1)


def _contient_mot(s: str, len_min: int) -> bool:
    n = len(s)
    return any(s[i:j] in LEXIQUE
               for i in range(n)
               for j in range(i + len_min, min(n, i + _WORD_MAX) + 1))


# Les chiffres ambigus : « 1 » vaut l ou i, « 0 » vaut o, « 2 » vaut z.
# Une seule table de correspondance manquerait phoen1x -> phoenix.
_AMBIGUS = {"1": ("l", "i"), "0": ("o",), "2": ("z",), "5": ("s",)}


def _variantes_alpha(p: str) -> List[str]:
    """Jusqu'a deux de-leetages du mot de passe, pour lever l'ambiguite."""
    base = _strip_to_alpha(p)
    if "1" not in p:
        return [base]
    alt = re.sub(r"[^a-z]", "",
                 "".join("i" if ch == "1" else LEET_MAP.get(ch, ch)
                         for ch in p.lower()))
    return [base] if alt == base else [base, alt]


def _lex_features(stripped: str) -> tuple[int, float, int, float, int]:
    """Couverture du mot de passe par un lexique de 70 000 mots.

    Motive par l'analyse d'erreurs : les erreurs les plus eloignees des
    seuils etaient des substitutions leet sur des mots courants
    (phoen1x, 3sp3ranza, gui113rmo, min3cr4ft). Comme `stripped` est deja
    de-leete, un lexique suffisamment large les capture.

    Renvoie : nombre de bases distinctes, part des lettres couvertes,
    longueur de la plus longue base, meilleur rang normalise (1.0 = aucune
    base trouvee), et 1 si le mot inverse contient une base (drowssap).
    """
    if not LEXIQUE or not stripped:
        return 0, 0.0, 0, 1.0, 0

    n = len(stripped)
    trouves = [(j - i, LEXIQUE[stripped[i:j]], i, j)
               for i in range(n)
               for j in range(i + 4, min(n, i + _WORD_MAX) + 1)
               if stripped[i:j] in LEXIQUE]

    inverse = int(_contient_mot(stripped[::-1], 5))
    if not trouves:
        return 0, 0.0, 0, 1.0, inverse

    meilleur_rang = min(r for _, r, _, _ in trouves) / LEXIQUE_N
    trouves.sort(key=lambda t: -t[0])              # plus longues d'abord
    couvert = [False] * n
    n_bases, plus_longue = 0, 0
    for longueur, _, i, j in trouves:
        if not any(couvert[i:j]):                  # pas de chevauchement
            for k in range(i, j):
                couvert[k] = True
            n_bases += 1
            plus_longue = max(plus_longue, longueur)
    return n_bases, sum(couvert) / n, plus_longue, meilleur_rang, inverse


def _strip_to_alpha(p: str) -> str:
    folded = "".join(LEET_MAP.get(ch, ch) for ch in p.lower())
    return re.sub(r"[^a-z]", "", folded)


# ---------------------------------------------------------------- extraction

def extract_features(password: str) -> Dict[str, float]:
    p = password or ""
    n = len(p)
    safe_n = n or 1

    n_upper = sum(ch.isupper() for ch in p)
    n_lower = sum(ch.islower() for ch in p)
    n_digits = sum(ch.isdigit() for ch in p)
    specials = [ch for ch in p if not ch.isalnum()]
    n_special = len(specials)
    n_unique = len(set(p))
    charset = _charset_size(p)
    counts = Counter(p)

    stripped = _strip_to_alpha(p)
    n_bases, n_covered, longest_base = _dict_coverage(stripped)
    # On retient la variante de de-leetage qui couvre le mieux le mot de passe
    lex_n, lex_cov, lex_len, lex_rank, lex_rev = max(
        (_lex_features(v) for v in _variantes_alpha(p)),
        key=lambda t: (t[1], t[2]))
    alpha_prefix = re.match(r"^[A-Za-z]+", p)
    digit_suffix = re.search(r"\d+$", p)
    vowels = sum(ch in "aeiouy" for ch in p.lower())

    n_classes = sum([n_lower > 0, n_upper > 0, n_digits > 0, n_special > 0])
    max_rep = _max_consecutive_repeat(p)

    feats: Dict[str, float] = {
        # --- Longueur
        "length": n,
        # --- Complexite
        "n_upper": n_upper,
        "n_lower": n_lower,
        "upper_ratio": n_upper / safe_n,
        "has_upper": int(n_upper > 0),
        "has_lower": int(n_lower > 0),
        # --- Numerique
        "n_digits": n_digits,
        "digit_ratio": n_digits / safe_n,
        "has_digit": int(n_digits > 0),
        # --- Symboles
        "n_special": n_special,
        "special_ratio": n_special / safe_n,
        "n_special_distinct": len(set(specials)),
        "has_special": int(n_special > 0),
        # --- Diversite
        "n_unique": n_unique,
        "unique_ratio": n_unique / safe_n,
        "charset_size": charset,
        "n_char_classes": n_classes,
        # --- Entropie (theorique = borne superieure, cf. limites au README)
        "entropy_theoretical": n * math.log2(charset),
        "entropy_shannon": _shannon(p),
        "entropy_per_char": _shannon(p) / safe_n,
        # --- Repetition
        "max_char_freq": max(counts.values()) if counts else 0,
        "max_consecutive_repeat": max_rep,
        "has_triple_repeat": int(max_rep >= 3),
        "repeated_block_len": _repeated_block_len(p),
        "repetition_ratio": 1 - (n_unique / safe_n),
        # --- Sequences
        "max_alpha_sequence": _max_run_in(p, LOWER),
        "max_digit_sequence": _max_run_in(p, DIGITS),
        "max_keyboard_run": _max_keyboard_run(p),
        # --- Structure
        "n_class_transitions": sum(
            p[i].isalpha() != p[i + 1].isalpha() for i in range(n - 1)
        ),
        "alpha_prefix_len": len(alpha_prefix.group()) if alpha_prefix else 0,
        "digit_suffix_len": len(digit_suffix.group()) if digit_suffix else 0,
        "ends_with_year": int(bool(re.search(r"(19|20)\d{2}$", p))),
        "ends_with_digits": int(bool(digit_suffix)),
        "ends_with_special": int(bool(p) and not p[-1].isalnum()),
        "n_leet_substitutions": _count_leet(p),
        "has_leet": int(_count_leet(p) > 0),
        # --- Previsibilite
        "common_base_hit": int(n_bases > 0),
        "n_common_bases": n_bases,
        "dict_coverage_ratio": (n_covered / len(stripped)) if stripped else 0.0,
        "max_base_len": longest_base,
        "stripped_len": len(stripped),
        "vowel_ratio": vowels / safe_n,
        "is_all_lower_alpha": int(bool(p) and p.isalpha() and p.islower()),
        "is_all_digits": int(bool(p) and p.isdigit()),
        "looks_like_word_year": int(
            bool(re.fullmatch(r"[A-Za-z]{3,}(19|20)\d{2}[!@#$]?", p))
        ),
        # --- Previsibilite lexicale
        "lex_n_bases": lex_n,
        "lex_coverage": lex_cov,
        "lex_max_base_len": lex_len,
        "lex_best_rank": lex_rank,
        "lex_reversed_hit": lex_rev,
    }
    return {k: feats[k] for k in FEATURE_ORDER}


def extract_batch(passwords) -> "object":
    import pandas as pd
    return pd.DataFrame([extract_features(p) for p in passwords], columns=FEATURE_ORDER)


if __name__ == "__main__":
    for demo in ["123456", "Password2024!", "k7#Qv!mZ2rLp9Xw", "aaaaaa", "azerty123"]:
        f = extract_features(demo)
        print(f"{demo:20s} len={f['length']:<3.0f} H={f['entropy_theoretical']:6.1f} "
              f"seq={f['max_digit_sequence']:.0f} common={f['common_base_hit']:.0f}")
