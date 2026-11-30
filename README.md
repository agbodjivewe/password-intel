# Analyse intelligente des mots de passe

Classification de la robustesse d'un mot de passe par apprentissage automatique
**explicable**. Projet de cybersécurité, Master 2 Data Science & IA,
Université Mundiapolis — Sujet 5.

**AGBODJIVE Wilfried Jada · Mouhamed Diagne**

---

## Résultats

| | |
|---|---|
| Modèle retenu | Random Forest, 400 arbres |
| Caractéristiques | 50, réparties sur les 9 catégories du cahier des charges |
| Corpus | 669 635 mots de passe réels, ré-étiquetés par zxcvbn |
| Exactitude | **0,8438** |
| F1-macro | **0,8260** |
| Taux d'erreur | 15,62 % |
| Faux « fort » sur un mot de passe faible | **0,9 %** |

Le rapport complet — méthodologie, état de l'art, analyse des erreurs, limites —
est le livrable principal ; ce fichier ne couvre que l'installation et l'exécution.

## Ce que le projet démontre

Les étiquettes livrées avec le jeu de données Kaggle de référence sont une
**fonction déterministe de la longueur** :

```
longueur <= 7        -> faible
8 <= longueur <= 13  -> moyen
longueur >= 14       -> fort
```

Cette règle reproduit 100,0000 % des étiquettes, sans une seule exception sur
669 640 lignes. Un modèle entraîné dessus n'apprend rien d'autre que deux
seuils entiers, et les scores de 99 % couramment publiés sur ce jeu de données
ne mesurent aucune robustesse.

Le projet conserve les mots de passe — des données réelles — et recalcule les
étiquettes avec zxcvbn. La tâche redevient un véritable problème
d'apprentissage : la longueur seule passe de 1,0000 à 0,5638 de F1-macro.

## Installation

Prérequis : Python 3.11+, Node.js 20+ (pour l'interface), un compte Kaggle.

```powershell
git clone <url-du-depot>
cd password-intel

py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Si PowerShell refuse l'activation :
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### Le jeu de données n'est pas dans le dépôt

Les mots de passe proviennent d'une fuite réelle (000webhost). Ils ne sont
**ni versionnés ni redistribués**, conformément à la section Éthique du
rapport. Chacun le télécharge lui-même :

1. <https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset>
2. Décompresser l'archive dans `data/raw/`
3. Vérifier la présence de `data/raw/data.csv` (~10 Mo, environ 670 000 lignes)

## Exécution

```powershell
# 1. Audit des étiquettes d'origine + ré-étiquetage par zxcvbn   (~2 min)
python src\relabel.py -n 0

# 2. Lexique de référence, 71 668 mots en/es/pt/fr                (~1 min)
python src\build_lexicon.py

# 3. Vérification — doit afficher 50 caractéristiques
python src\features.py

# 4. Test de trivialité, sur les deux étiquetages                 (~30 s)
python src\check_trivial.py

# 5. Comparaison des 4 modèles puis réentraînement sur tout       (~5 min)
python src\train.py --sample 30000 --final-full

# 6. Explicabilité et analyse des erreurs
python src\xai.py
python src\error_analysis.py

# 7. Figures du rapport                                           (~4 min)
python src\make_figures.py
python src\make_learning_curve.py
```

### Application web

Deux terminaux :

```powershell
# terminal 1 — API
uvicorn api.main:app --reload --port 8000     # http://127.0.0.1:8000/docs

# terminal 2 — interface
cd web
npm install
npm run dev                                    # http://127.0.0.1:5173
```

Déploiement complet : `docker compose up --build`.

## Structure

```
src/
  relabel.py           audit des étiquettes PARS + ré-étiquetage zxcvbn
  build_lexicon.py     lexique de référence (wordfreq, 4 langues)
  features.py          50 caractéristiques — FEATURE_ORDER est un contrat
  check_trivial.py     LUDS seul contre les 50 caractéristiques
  train.py             4 modèles, GridSearch, réentraînement final
  xai.py               SHAP global et local
  error_analysis.py    répartition des erreurs, part imputable aux seuils
  recommend.py         recommandations dérivées des faiblesses détectées
  make_figures.py      6 figures du rapport
  make_learning_curve.py
  load_dataset.py      chargement brut (documenté, non requis par le pipeline)
  labeling.py          estimateur de devinettes maison — outil d'audit
api/main.py            FastAPI : /health /metrics /analyze
web/                   React + Vite (JSX), jauge, SHAP, radar
```

## Confidentialité

Imposé par le cahier des charges et vérifiable dans le code :

- Aucune persistance du mot de passe analysé : ni base, ni fichier, ni journal
- `access_log off` sur la route d'analyse (`web/nginx.conf`)
- Aucun appel vers un service externe ; CORS restreint aux origines déclarées
- Ni URL, ni `localStorage`, ni `sessionStorage` côté client

Vérification : `grep -rn "localStorage\|sessionStorage" web/src/` doit ne rien renvoyer.

## Limites

Estimation pédagogique. Les étiquettes proviennent de zxcvbn, un estimateur
publié mais qui reste une heuristique : le modèle apprend à l'approcher, non à
mesurer un taux de craquage observé. L'entropie théorique affichée suppose un
tirage uniforme et majore largement la résistance d'une chaîne humaine. Le
système ne constitue pas une garantie de résistance à une attaque réelle.
