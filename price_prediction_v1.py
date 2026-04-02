#!/usr/bin/env python3
"""
V1 - IA de prédiction de prix (offline) à partir de fichiers ZIP.

Pipeline:
1) Charge les ZIP dans ./data/zips
2) Extrait et détecte les fichiers OHLCV (XLSX/CSV)
3) Normalise les colonnes
4) Crée des features simples
5) Entraîne 2 modèles:
   - classification: direction prochaine bougie
   - régression: prochain close
6) Affiche métriques + exemples récents
"""

from __future__ import annotations

import argparse
import math
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

# Alias possibles pour faciliter l'adaptation aux fichiers réels.
COLUMN_ALIASES: Dict[str, List[str]] = {
    "timestamp": [
        "timestamp",
        "time",
        "datetime",
        "date",
        "open_time",
        "candle_time",
        "ts",
    ],
    "open": ["open", "o", "price_open"],
    "high": ["high", "h", "price_high"],
    "low": ["low", "l", "price_low"],
    "close": ["close", "c", "price_close", "last"],
    "volume": ["volume", "vol", "v", "qty", "quantity", "tick_volume"],
}

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class DataFormatError(Exception):
    """Exception métier pour les problèmes de format de données."""


def normalize_column_name(name: str) -> str:
    """Normalise un nom de colonne (minuscules + underscores)."""
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def detect_ohlcv_file(file_path: Path) -> bool:
    """Heuristique simple pour identifier un fichier OHLCV."""
    try:
        if file_path.suffix.lower() == ".xlsx":
            sample_df = pd.read_excel(file_path, nrows=50, engine="openpyxl")
        elif file_path.suffix.lower() == ".csv":
            sample_df = pd.read_csv(file_path, nrows=50)
        else:
            return False
    except Exception:
        return False

    normalized = [normalize_column_name(c) for c in sample_df.columns]
    score = 0
    for canonical, aliases in COLUMN_ALIASES.items():
        if any(alias in normalized for alias in aliases):
            score += 1

    # On considère "probablement OHLCV" si au moins 5 colonnes clés trouvées.
    return score >= 5


def load_file_to_dataframe(file_path: Path) -> pd.DataFrame:
    """Charge un fichier xlsx/csv vers DataFrame."""
    if file_path.suffix.lower() == ".xlsx":
        return pd.read_excel(file_path, engine="openpyxl")
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    raise DataFormatError(f"Format non supporté: {file_path}")


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mappe les colonnes réelles vers les colonnes canoniques OHLCV."""
    rename_map: Dict[str, str] = {}
    normalized_to_original = {normalize_column_name(col): col for col in df.columns}

    for canonical, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            if alias in normalized_to_original:
                found = normalized_to_original[alias]
                break
        if found is not None:
            rename_map[found] = canonical

    mapped_df = df.rename(columns=rename_map).copy()
    missing = [col for col in REQUIRED_COLUMNS if col not in mapped_df.columns]
    if missing:
        raise DataFormatError(
            f"Colonnes OHLCV manquantes après mapping: {missing}. "
            f"Colonnes disponibles: {list(df.columns)}"
        )

    return mapped_df[REQUIRED_COLUMNS].copy()


def standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie/convertit les colonnes et trie chronologiquement."""
    df = map_columns(df)

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

    if len(df) < 100:
        raise DataFormatError(
            "Pas assez de lignes après nettoyage (minimum recommandé: 100)."
        )

    return df


def build_features(df: pd.DataFrame, ma_short: int = 5, ma_long: int = 20, vol_window: int = 20) -> pd.DataFrame:
    """Crée des features explicables et simples pour débuter."""
    f = df.copy()

    f["return_1"] = f["close"].pct_change()
    f["body_size"] = (f["close"] - f["open"]).abs()
    f["upper_wick"] = f["high"] - f[["open", "close"]].max(axis=1)
    f["lower_wick"] = f[["open", "close"]].min(axis=1) - f["low"]
    f["range"] = f["high"] - f["low"]
    f["volume_raw"] = f["volume"]

    f[f"ma_{ma_short}"] = f["close"].rolling(ma_short).mean()
    f[f"ma_{ma_long}"] = f["close"].rolling(ma_long).mean()
    f["volatility"] = f["return_1"].rolling(vol_window).std()

    # Cibles (horizon = 1 bougie suivante)
    f["next_close"] = f["close"].shift(-1)
    f["target_direction"] = (f["next_close"] > f["close"]).astype(int)

    feature_cols = [
        "return_1",
        "body_size",
        "upper_wick",
        "lower_wick",
        "range",
        "volume_raw",
        f"ma_{ma_short}",
        f"ma_{ma_long}",
        "volatility",
    ]

    f = f.dropna(subset=feature_cols + ["next_close", "target_direction"]).reset_index(drop=True)
    if len(f) < 50:
        raise DataFormatError("Pas assez de lignes pour entraîner un modèle après feature engineering.")

    return f


def time_train_test_split(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe chronologique (pas de shuffle pour séries temporelles)."""
    split_idx = int(len(df) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError("test_size invalide pour la taille de dataset.")
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def train_models(
    train_df: pd.DataFrame,
    classifier_type: str,
    regressor_type: str,
    feature_cols: List[str],
):
    """Entraîne un classifieur et un régresseur."""
    x_train = train_df[feature_cols]
    y_train_cls = train_df["target_direction"]
    y_train_reg = train_df["next_close"]

    if classifier_type == "logreg":
        clf = LogisticRegression(max_iter=1000)
    else:
        clf = RandomForestClassifier(n_estimators=200, random_state=42)

    if regressor_type == "linear":
        reg = LinearRegression()
    else:
        reg = RandomForestRegressor(n_estimators=300, random_state=42)

    clf.fit(x_train, y_train_cls)
    reg.fit(x_train, y_train_reg)
    return clf, reg


def evaluate_models(clf, reg, test_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    """Calcule les métriques de base demandées."""
    x_test = test_df[feature_cols]

    y_true_cls = test_df["target_direction"]
    y_pred_cls = clf.predict(x_test)
    accuracy = accuracy_score(y_true_cls, y_pred_cls)

    y_true_reg = test_df["next_close"]
    y_pred_reg = reg.predict(x_test)
    mae = mean_absolute_error(y_true_reg, y_pred_reg)
    rmse = math.sqrt(mean_squared_error(y_true_reg, y_pred_reg))

    return {
        "accuracy": accuracy,
        "mae": mae,
        "rmse": rmse,
    }


def print_recent_predictions(
    df: pd.DataFrame,
    clf,
    reg,
    feature_cols: List[str],
    n_rows: int = 10,
) -> None:
    """Affiche quelques prédictions récentes vs réalité pour inspection rapide."""
    sample = df.tail(n_rows).copy()
    x = sample[feature_cols]

    sample["pred_direction"] = clf.predict(x)
    sample["pred_next_close"] = reg.predict(x)

    sample["real_direction"] = sample["target_direction"]
    sample["real_next_close"] = sample["next_close"]

    display_cols = [
        "timestamp",
        "close",
        "pred_direction",
        "real_direction",
        "pred_next_close",
        "real_next_close",
    ]
    print("\n=== Prédictions récentes (test) ===")
    print(sample[display_cols].to_string(index=False))


def extract_zip_files(zip_dir: Path, extract_dir: Path) -> List[Path]:
    """Extrait tous les ZIP trouvés et retourne la liste des fichiers extraits."""
    if not zip_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable: {zip_dir}")

    zip_files = sorted(zip_dir.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"Aucun fichier ZIP trouvé dans {zip_dir}")

    extracted_files: List[Path] = []
    for zip_path in zip_files:
        target_dir = extract_dir / zip_path.stem
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(target_dir)
        extracted_files.extend([p for p in target_dir.rglob("*") if p.is_file()])

    return extracted_files


def collect_ohlcv_data(zip_dir: Path, keep_extracted: bool = False) -> pd.DataFrame:
    """Collecte et fusionne les datasets OHLCV trouvés dans les ZIP."""
    if keep_extracted:
        extract_dir = Path("data/extracted")
        extract_dir.mkdir(parents=True, exist_ok=True)
        all_files = extract_zip_files(zip_dir, extract_dir)
    else:
        with TemporaryDirectory() as tmp:
            extract_dir = Path(tmp)
            all_files = extract_zip_files(zip_dir, extract_dir)

            # NOTE: on retourne avant la suppression du dossier temporaire.
            return _load_ohlcv_from_files(all_files)

    return _load_ohlcv_from_files(all_files)


def _load_ohlcv_from_files(files: List[Path]) -> pd.DataFrame:
    """Charge uniquement les fichiers OHLCV compatibles."""
    candidates = [
        p for p in files if p.suffix.lower() in {".xlsx", ".csv"} and detect_ohlcv_file(p)
    ]

    if not candidates:
        raise DataFormatError(
            "Aucun fichier OHLCV détecté automatiquement. "
            "Vérifiez les colonnes ou adaptez COLUMN_ALIASES."
        )

    frames = []
    for file_path in candidates:
        try:
            raw_df = load_file_to_dataframe(file_path)
            clean_df = standardize_ohlcv(raw_df)
            frames.append(clean_df)
            print(f"[OK] Fichier OHLCV chargé: {file_path} ({len(clean_df)} lignes)")
        except Exception as exc:
            print(f"[WARN] Fichier ignoré ({file_path}): {exc}")

    if not frames:
        raise DataFormatError("Tous les fichiers candidats OHLCV ont échoué au parsing.")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return merged


def run_pipeline(args: argparse.Namespace) -> None:
    """Orchestre le pipeline complet V1."""
    print("=== Démarrage pipeline V1 (offline) ===")

    df = collect_ohlcv_data(zip_dir=Path(args.zip_dir), keep_extracted=args.keep_extracted)
    print(f"Données OHLCV consolidées: {len(df)} lignes")

    feat_df = build_features(
        df,
        ma_short=args.ma_short,
        ma_long=args.ma_long,
        vol_window=args.vol_window,
    )

    feature_cols = [
        "return_1",
        "body_size",
        "upper_wick",
        "lower_wick",
        "range",
        "volume_raw",
        f"ma_{args.ma_short}",
        f"ma_{args.ma_long}",
        "volatility",
    ]

    train_df, test_df = time_train_test_split(feat_df, test_size=args.test_size)
    print(f"Train: {len(train_df)} lignes | Test: {len(test_df)} lignes")

    clf, reg = train_models(
        train_df=train_df,
        classifier_type=args.classifier,
        regressor_type=args.regressor,
        feature_cols=feature_cols,
    )

    metrics = evaluate_models(clf, reg, test_df, feature_cols)

    print("\n=== Métriques ===")
    print(f"Accuracy (direction): {metrics['accuracy']:.4f}")
    print(f"MAE (next close): {metrics['mae']:.6f}")
    print(f"RMSE (next close): {metrics['rmse']:.6f}")

    print_recent_predictions(test_df, clf, reg, feature_cols, n_rows=args.preview_rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V1 prédiction prochaine bougie à partir de ZIP OHLCV")
    parser.add_argument("--zip-dir", default="data/zips", help="Dossier contenant les ZIP")
    parser.add_argument("--keep-extracted", action="store_true", help="Conserver les fichiers extraits")
    parser.add_argument("--classifier", choices=["rf", "logreg"], default="rf")
    parser.add_argument("--regressor", choices=["rf", "linear"], default="rf")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--ma-short", type=int, default=5)
    parser.add_argument("--ma-long", type=int, default=20)
    parser.add_argument("--vol-window", type=int, default=20)
    parser.add_argument("--preview-rows", type=int, default=10)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        run_pipeline(args)
        return 0
    except FileNotFoundError as exc:
        print(f"[ERREUR] {exc}")
        print("Astuce: placez vos ZIP dans le dossier data/zips.")
        return 1
    except DataFormatError as exc:
        print(f"[ERREUR FORMAT] {exc}")
        return 2
    except Exception as exc:
        print(f"[ERREUR INATTENDUE] {exc}")
        return 99


if __name__ == "__main__":
    sys.exit(main())
