"""
Entraînement et comparaison des modèles de classification de robustesse.

Répond aux sections 3.2 et 9 du cahier des charges :
 - au moins trois algorithmes comparés
 - accuracy, précision / rappel / F1 par classe, matrice de confusion
 - validation croisée stratifiée
 - temps d'entraînement et complexité
 - gestion du déséquilibre des classes

Entrée  : data/processed/passwords.csv  (colonnes : password, label)
Sorties : models/model.pkl, models/model_rf.pkl, models/model_dt.pkl,
          models/metrics.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_ORDER, extract_batch

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LABELS = ["Faible", "Moyen", "Fort"]
SEED = 42


def load_data(path: Path, sample: int | None) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[], dtype={"password": str})
    before = len(df)
    df = df.drop_duplicates(subset="password")      # anti-fuite (section 5)
    if before != len(df):
        print(f"[data] {before} -> {len(df)} après déduplication")

    if sample and sample < len(df):
        frac = sample / len(df)
        parts = [g.sample(max(int(round(len(g) * frac)), 1), random_state=SEED)
                 for _, g in df.groupby("label")]
        df = pd.concat(parts).sample(frac=1.0, random_state=SEED)
        print(f"[data] sous-échantillon stratifié : {len(df)} lignes")
    return df.reset_index(drop=True)


MODEL_SPACE = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        {"max_depth": [8, 14, None], "min_samples_leaf": [1, 5, 20]},
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1,
                               class_weight="balanced_subsample"),
        {"n_estimators": [200, 400], "max_depth": [14, None],
         "min_samples_leaf": [1, 3]},
    ),
    # StandardScaler DANS le pipeline : si on standardise avant le découpage,
    # les statistiques du test fuitent dans l'entraînement.
    "KNN": (
        Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=-1))]),
        {"clf__n_neighbors": [5, 11, 21], "clf__weights": ["uniform", "distance"]},
    ),
    "SVM_RBF": (
        Pipeline([("sc", StandardScaler()),
                  ("clf", SVC(kernel="rbf", class_weight="balanced",
                              probability=True, random_state=SEED))]),
        {"clf__C": [1, 10], "clf__gamma": ["scale", 0.1]},
    ),
}


def complexity(name: str, est) -> str:
    if name == "DecisionTree":
        return f"profondeur={est.get_depth()}, feuilles={est.get_n_leaves()}"
    if name == "RandomForest":
        return (f"{len(est.estimators_)} arbres, profondeur moy."
                f"={np.mean([t.get_depth() for t in est.estimators_]):.1f}")
    if name == "KNN":
        return f"k={est.named_steps['clf'].n_neighbors}, instance-based"
    if name == "SVM_RBF":
        return f"{int(est.named_steps['clf'].n_support_.sum())} vecteurs de support"
    return "-"


def refit_corpus_complet(nom: str, params: dict, data: str) -> dict:
    """Reentraine le modele retenu sur la TOTALITE du corpus.

    Le GridSearch tourne sur un echantillon : 24 fits par modele, le corpus
    complet y serait 21 fois plus lent sans changer les hyperparametres
    selectionnes. Le modele livre, lui, profite de toutes les donnees.
    La courbe d'apprentissage (make_learning_curve.py) justifie ce choix :
    +0,0135 de F1-macro entre 30 000 et 400 000 exemples.
    """
    print("\n=== Reentrainement du champion sur le corpus complet ===")
    df = pd.read_csv(ROOT / data, keep_default_na=False, na_values=[],
                     dtype={"password": str}).drop_duplicates(subset="password")
    print(f"[final] {len(df)} mots de passe")

    t0 = time.perf_counter()
    X = extract_batch(df["password"].tolist())
    print(f"[final] extraction : {time.perf_counter() - t0:.1f}s")
    y = df["label"].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    est = clone(MODEL_SPACE[nom][0])
    est.set_params(**{k: _parse(v) for k, v in params.items()})
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - t0

    y_pred = est.predict(X_te)
    rep = classification_report(y_te, y_pred, target_names=LABELS,
                                output_dict=True, zero_division=0)
    res = {
        "n_train": len(X_tr), "n_test": len(X_te),
        "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1_macro": round(float(rep["macro avg"]["f1-score"]), 4),
        "per_class": {lab: {m: round(rep[lab][m], 4)
                            for m in ("precision", "recall", "f1-score", "support")}
                      for lab in LABELS},
        "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
        "fit_time_s": round(fit_time, 2),
        "complexity": complexity(nom, est),
    }
    print(f"[final] acc={res['test_accuracy']:.4f}  "
          f"F1-macro={res['test_f1_macro']:.4f}  fit={res['fit_time_s']}s")

    joblib.dump({"model": est, "features": FEATURE_ORDER, "labels": LABELS,
                 "name": nom}, MODELS / "model.pkl", compress=("xz", 3))
    print("[final] models/model.pkl remplace par le modele corpus complet")
    return res


def _parse(v):
    """GridSearch a serialise les parametres en chaines pour metrics.json."""
    if isinstance(v, str):
        if v == "None":
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return v


def main(data: str = "data/processed/passwords.csv",
         sample: int | None = 30000,
         skip_svm: bool = False,
         final_full: bool = False):
    MODELS.mkdir(exist_ok=True)
    df = load_data(ROOT / data, sample)
    X = extract_batch(df["password"].tolist())
    y = df["label"].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)
    print(f"[split] train={len(X_tr)} val={len(X_val)} test={len(X_te)}")

    # Référence : un classifieur constant. Avec 74 % sur une seule classe,
    # l'accuracy seule serait trompeuse — d'où le F1-macro partout.
    dum = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    dp = dum.predict(X_te)
    print(f"[baseline] accuracy={accuracy_score(y_te, dp):.4f} "
          f"F1-macro={f1_score(y_te, dp, average='macro'):.4f}")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    space = {k: v for k, v in MODEL_SPACE.items() if not (skip_svm and k == "SVM_RBF")}
    results, fitted = {}, {}

    for name, (est, grid) in space.items():
        print(f"\n=== {name} ===")
        search = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        t0 = time.perf_counter()
        search.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - t0

        best = search.best_estimator_
        t0 = time.perf_counter()
        y_pred = best.predict(X_te)
        pred_ms = (time.perf_counter() - t0) / len(X_te) * 1000

        rep = classification_report(y_te, y_pred, target_names=LABELS,
                                    output_dict=True, zero_division=0)
        results[name] = {
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "cv_f1_macro": round(float(search.best_score_), 4),
            "val_f1_macro": round(float(f1_score(y_val, best.predict(X_val),
                                                 average="macro")), 4),
            "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "test_f1_macro": round(float(rep["macro avg"]["f1-score"]), 4),
            "per_class": {lab: {m: round(rep[lab][m], 4)
                                for m in ("precision", "recall", "f1-score", "support")}
                          for lab in LABELS},
            "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
            "fit_time_s": round(fit_time, 2),
            "predict_ms_per_sample": round(pred_ms, 4),
            "complexity": complexity(name, best),
        }
        fitted[name] = best
        r = results[name]
        print(f"  acc={r['test_accuracy']:.4f}  F1-macro={r['test_f1_macro']:.4f}  "
              f"fit={r['fit_time_s']}s  [{r['complexity']}]")

    champion = max(results, key=lambda k: (results[k]["test_f1_macro"],
                                           -results[k]["predict_ms_per_sample"]))
    print(f"\n>>> Modèle retenu : {champion}")

    # compress : une forêt de 400 arbres non élagués pèse plus de 100 Mo brute
    def save(est, name, fname):
        joblib.dump({"model": est, "features": FEATURE_ORDER,
                     "labels": LABELS, "name": name},
                    MODELS / fname, compress=("xz", 3))

    save(fitted[champion], champion, "model.pkl")
    save(fitted["RandomForest"], "RandomForest", "model_rf.pkl")  # pour SHAP
    save(fitted["DecisionTree"], "DecisionTree", "model_dt.pkl")

    final = None
    if final_full:
        final = refit_corpus_complet(champion, results[champion]["best_params"], data)

    (MODELS / "metrics.json").write_text(json.dumps(
        {"champion": champion, "n_train": len(X_tr), "n_test": len(X_te),
         "class_distribution": {LABELS[int(k)]: int(v) for k, v
                                in pd.Series(y).value_counts().sort_index().items()},
         "models": results,
         "final_corpus_complet": final}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ok] models/model.pkl + metrics.json écrits")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/passwords.csv")
    ap.add_argument("--sample", type=int, default=30000,
                    help="taille du jeu d'entraînement (0 = tout)")
    ap.add_argument("--skip-svm", action="store_true",
                    help="ignorer le SVM, de loin le plus lent")
    ap.add_argument("--final-full", action="store_true",
                    help="reentrainer le champion sur le corpus complet")
    a = ap.parse_args()
    main(a.data, a.sample or None, a.skip_svm, a.final_full)
