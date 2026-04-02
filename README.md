# V1 - IA de prédiction de prix (offline)

Ce projet fournit une **V1 simple et pédagogique** pour prédire la prochaine bougie à partir de données historiques **OHLCV** stockées dans des fichiers ZIP.

## Arborescence proposée

```text
SOFTEVER/
├── data/
│   ├── zips/           # Déposez ici vos fichiers ZIP
│   └── extracted/      # Optionnel: fichiers extraits (si --keep-extracted)
├── price_prediction_v1.py
├── requirements.txt
└── README.md
```

## Ce que fait le script

`price_prediction_v1.py` exécute le pipeline suivant:

1. Charge automatiquement tous les ZIP présents dans `data/zips/`
2. Extrait les fichiers
3. Détecte les fichiers OHLCV (XLSX/CSV)
4. Normalise les colonnes (`timestamp, open, high, low, close, volume`)
5. Trie chronologiquement
6. Crée des features simples:
   - rendement (`return_1`)
   - taille du corps
   - mèches haute / basse
   - range
   - volume
   - moyenne mobile courte / longue
   - volatilité glissante
7. Crée les cibles:
   - classification: direction de la prochaine bougie
   - régression: prochain close
8. Fait un split train/test chronologique
9. Entraîne:
   - classifieur: `RandomForestClassifier` (ou `LogisticRegression`)
   - régresseur: `RandomForestRegressor` (ou `LinearRegression`)
10. Affiche:
   - accuracy (direction)
   - MAE / RMSE (next close)
   - un aperçu des prédictions récentes

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Où mettre les fichiers ZIP

Copiez vos archives dans:

```text
data/zips/
```

## Lancer le script

Commande simple:

```bash
python price_prediction_v1.py
```

Exemple avec options:

```bash
python price_prediction_v1.py \
  --zip-dir data/zips \
  --classifier rf \
  --regressor rf \
  --test-size 0.2 \
  --ma-short 5 \
  --ma-long 20 \
  --vol-window 20 \
  --preview-rows 10
```

Pour conserver les fichiers extraits:

```bash
python price_prediction_v1.py --keep-extracted
```

## Comprendre les résultats

- `Accuracy`: qualité de prédiction de la direction (hausse/baisse)
- `MAE`: erreur absolue moyenne sur le prochain close
- `RMSE`: erreur quadratique moyenne (racine)
- Le tableau final compare, sur les dernières lignes test:
  - direction prédite vs réelle
  - prochain close prédit vs réel

## Limites de cette V1 (important)

- Pas de connexion live au marché
- Pas d’envoi d’ordres
- Pas de deep learning ni reinforcement learning
- Features volontairement simples
- Le script utilise une détection automatique des colonnes; si vos formats diffèrent, il faut ajuster `COLUMN_ALIASES` dans `price_prediction_v1.py`.

## Pistes V2

- Ajouter les données trades (CSV) et bid/ask (XLSX)
- Ajouter des features temporelles (heure, jour, sessions)
- Validation walk-forward plus robuste
- Sauvegarde des modèles (`joblib`) et rapport d’évaluation
- Pipeline multi-actifs / multi-timeframes
