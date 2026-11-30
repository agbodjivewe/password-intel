"""
Module d'explicabilite (section 3.3 du cahier des charges).

SHAP TreeExplainer sur le modele a base d'arbres : exact, deterministe et
assez rapide pour une requete interactive. Les contributions locales sont
exposees sous forme JSON pour le frontend (waterfall / barres signees).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import shap

from features import FEATURE_ORDER, extract_batch, extract_features

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# Libelles lisibles pour l'interface
FEATURE_LABELS: Dict[str, str] = {
    "length": "Longueur", "n_upper": "Majuscules", "n_lower": "Minuscules",
    "upper_ratio": "Part de majuscules", "has_upper": "Contient une majuscule",
    "has_lower": "Contient une minuscule", "n_digits": "Chiffres",
    "digit_ratio": "Part de chiffres", "has_digit": "Contient un chiffre",
    "n_special": "Caract\u00e8res sp\u00e9ciaux", "special_ratio": "Part de sp\u00e9ciaux",
    "n_special_distinct": "Sp\u00e9ciaux distincts", "has_special": "Contient un sp\u00e9cial",
    "n_unique": "Caract\u00e8res uniques", "unique_ratio": "Diversit\u00e9",
    "charset_size": "Taille de l'alphabet", "n_char_classes": "Classes de caract\u00e8res",
    "entropy_theoretical": "Entropie th\u00e9orique", "entropy_shannon": "Entropie de Shannon",
    "entropy_per_char": "Entropie par caract\u00e8re", "max_char_freq": "Caract\u00e8re le plus r\u00e9p\u00e9t\u00e9",
    "max_consecutive_repeat": "R\u00e9p\u00e9tition cons\u00e9cutive", "has_triple_repeat": "Triple r\u00e9p\u00e9tition",
    "repeated_block_len": "Bloc r\u00e9p\u00e9t\u00e9", "repetition_ratio": "Taux de r\u00e9p\u00e9tition",
    "max_alpha_sequence": "S\u00e9quence alphab\u00e9tique", "max_digit_sequence": "S\u00e9quence num\u00e9rique",
    "max_keyboard_run": "Motif clavier", "n_class_transitions": "Transitions de classe",
    "alpha_prefix_len": "Pr\u00e9fixe alphab\u00e9tique", "digit_suffix_len": "Suffixe num\u00e9rique",
    "ends_with_year": "Termine par une ann\u00e9e", "ends_with_digits": "Termine par des chiffres",
    "ends_with_special": "Termine par un sp\u00e9cial", "n_leet_substitutions": "Substitutions leet",
    "has_leet": "Contient du leet", "common_base_hit": "Base courante d\u00e9tect\u00e9e",
    "n_common_bases": "Bases courantes (nombre)", "dict_coverage_ratio": "Couverture lexicale",
    "max_base_len": "Base la plus longue",
    "stripped_len": "Longueur alphab\u00e9tique", "vowel_ratio": "Part de voyelles",
    "is_all_lower_alpha": "Minuscules seules", "is_all_digits": "Chiffres seuls",
    "looks_like_word_year": "Structure mot + ann\u00e9e",
}


def _modele_par_defaut() -> Path:
    """Le modele livre, s'il est a base d'arbres ; sinon la foret de secours.

    model.pkl est le champion, eventuellement reentraine sur le corpus
    complet : c'est celui que sert l'API, donc celui qu'il faut expliquer.
    model_rf.pkl ne sert que si le champion n'est pas un modele a base
    d'arbres, car TreeExplainer en a besoin.
    """
    principal = MODELS / "model.pkl"
    if principal.exists():
        bundle = joblib.load(principal)
        if hasattr(bundle["model"], "estimators_") or hasattr(bundle["model"], "tree_"):
            return principal
    return MODELS / "model_rf.pkl"


class Explainer:
    """Encapsule le modele et son explainer SHAP."""

    def __init__(self, model_path: Path | None = None, background: int = 300):
        bundle = joblib.load(model_path or _modele_par_defaut())
        self.model = bundle["model"]
        self.labels: List[str] = bundle["labels"]
        self.name: str = bundle["name"]
        if bundle["features"] != FEATURE_ORDER:
            raise SystemExit(
                f"Modele obsolete : il attend {len(bundle['features'])} caracteristiques, "
                f"features.py en produit {len(FEATURE_ORDER)}. Relancez train.py.")
        self.explainer = shap.TreeExplainer(self.model)
        self.global_importance = self._global_importance()

    def _global_importance(self) -> List[dict]:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return []
        order = np.argsort(imp)[::-1]
        return [{"feature": FEATURE_ORDER[i],
                 "label": FEATURE_LABELS.get(FEATURE_ORDER[i], FEATURE_ORDER[i]),
                 "importance": round(float(imp[i]), 5)} for i in order]

    def explain(self, password: str, top_k: int = 8) -> dict:
        feats = extract_features(password)
        row = pd.DataFrame([feats], columns=FEATURE_ORDER)

        proba = self.model.predict_proba(row)[0]
        pred = int(np.argmax(proba))

        raw = self.explainer.shap_values(row)
        # shap >=0.45 renvoie (1, n_features, n_classes) pour le multiclasse
        arr = np.array(raw)
        if arr.ndim == 3:
            contrib = arr[0, :, pred] if arr.shape[-1] == len(self.labels) else arr[pred][0]
        elif isinstance(raw, list):
            contrib = np.array(raw[pred])[0]
        else:
            contrib = arr[0]
        contrib = np.asarray(contrib, dtype=float).ravel()

        items = [{
            "feature": FEATURE_ORDER[i],
            "label": FEATURE_LABELS.get(FEATURE_ORDER[i], FEATURE_ORDER[i]),
            "value": round(float(feats[FEATURE_ORDER[i]]), 4),
            "shap": round(float(contrib[i]), 5),
            "direction": "renforce" if contrib[i] > 0 else "affaiblit",
        } for i in range(len(FEATURE_ORDER))]
        items.sort(key=lambda d: abs(d["shap"]), reverse=True)

        base = self.explainer.expected_value
        base_val = float(np.ravel([base])[pred]) if np.size(base) > 1 else float(np.ravel([base])[0])

        return {
            "predicted_class": pred,
            "predicted_label": self.labels[pred],
            "probabilities": {self.labels[i]: round(float(p), 4)
                              for i, p in enumerate(proba)},
            "confidence": round(float(proba[pred]), 4),
            "base_value": round(base_val, 5),
            "top_contributions": items[:top_k],
            "all_contributions": items,
            "model": self.name,
        }


_SINGLETON: Explainer | None = None


def get_explainer() -> Explainer:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Explainer()
    return _SINGLETON


if __name__ == "__main__":
    ex = get_explainer()
    print("Top 8 features globales :")
    for d in ex.global_importance[:8]:
        print(f"  {d['label']:28s} {d['importance']:.4f}")
    for pwd in ["azerty123", "Soleil2024!", "k7#Qv!mZ2rLp9Xw"]:
        r = ex.explain(pwd)
        print(f"\n{pwd} -> {r['predicted_label']} ({r['confidence']:.0%})")
        for c in r["top_contributions"][:4]:
            print(f"   {c['label']:26s} val={c['value']:<8} shap={c['shap']:+.4f}")
