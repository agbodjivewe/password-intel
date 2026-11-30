"""
API FastAPI du projet « Analyse intelligente des mots de passe ».

Garanties de confidentialite (section 5 du cahier des charges) :
  - aucune persistance de la chaine recue (ni base, ni fichier)
  - aucun envoi vers un service externe
  - journalisation desactivee sur le corps des requetes ; seules les
    metadonnees non identifiantes (longueur, classe predite) sont tracees
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FEATURE_ORDER, extract_features   # noqa: E402
from labeling import log10_guesses                     # noqa: E402
from recommend import recommend                        # noqa: E402
from xai import FEATURE_LABELS, get_explainer          # noqa: E402

app = FastAPI(
    title="Password Intelligence API",
    description="Analyse de robustesse estimee par Machine Learning explicable.",
    version="1.0.0",
)
# En production le front est servi par nginx, qui relaie /api vers ce service :
# le navigateur ne voit alors qu'une seule origine et CORS ne s'applique pas.
# La variable ALLOWED_ORIGINS couvre le mode developpement (Vite sur :5173).
_DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)

FEATURE_GROUPS = {
    "Longueur": ["length", "stripped_len"],
    "Complexit\u00e9": ["n_upper", "n_lower", "upper_ratio", "n_char_classes"],
    "Num\u00e9rique": ["n_digits", "digit_ratio"],
    "Symboles": ["n_special", "special_ratio", "n_special_distinct"],
    "Diversit\u00e9": ["n_unique", "unique_ratio", "charset_size"],
    "Entropie": ["entropy_theoretical", "entropy_shannon", "entropy_per_char"],
    "R\u00e9p\u00e9tition": ["max_char_freq", "max_consecutive_repeat", "repeated_block_len",
                   "repetition_ratio"],
    "S\u00e9quences": ["max_alpha_sequence", "max_digit_sequence", "max_keyboard_run"],
    "Structure": ["n_class_transitions", "alpha_prefix_len", "digit_suffix_len",
                  "ends_with_year", "n_leet_substitutions"],
    "Pr\u00e9visibilit\u00e9": ["common_base_hit", "n_common_bases", "dict_coverage_ratio",
                      "max_base_len", "looks_like_word_year", "vowel_ratio",
                      "is_all_lower_alpha", "is_all_digits"],
}


class AnalyzeRequest(BaseModel):
    password: str = Field(..., max_length=128,
                          description="Mot de passe FICTIF de test uniquement.")


@app.get("/health")
def health():
    ex = get_explainer()
    return {"status": "ok", "model": ex.name, "n_features": len(FEATURE_ORDER)}


@app.get("/metrics")
def metrics():
    path = ROOT / "models" / "metrics.json"
    if not path.exists():
        raise HTTPException(404, "Lancez d'abord src/train.py")
    return json.loads(path.read_text())


@app.get("/global-importance")
def global_importance(top: int = 15):
    return {"importance": get_explainer().global_importance[:top]}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    pwd = req.password
    if not pwd:
        raise HTTPException(422, "Chaine vide")

    ex = get_explainer()
    feats = extract_features(pwd)
    expl = ex.explain(pwd)

    # score 0-100 destine a la jauge : esperance ponderee des classes
    p = expl["probabilities"]
    score = round(100 * (0.08 * p["Faible"] + 0.52 * p["Moyen"] + 1.0 * p["Fort"]), 1)

    return {
        "predicted_label": expl["predicted_label"],
        "predicted_class": expl["predicted_class"],
        "confidence": expl["confidence"],
        "probabilities": p,
        "score": score,
        "log10_guesses_reference": round(log10_guesses(pwd), 2),
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "feature_labels": FEATURE_LABELS,
        "feature_groups": FEATURE_GROUPS,
        "explanation": expl["top_contributions"],
        "base_value": expl["base_value"],
        "recommendations": recommend(feats, expl["predicted_class"]),
        "model": expl["model"],
        "disclaimer": ("Estimation pedagogique fondee sur un modele entraine sur "
                       "donnees synthetiques. Ne constitue pas une garantie de "
                       "resistance a une attaque reelle."),
    }
