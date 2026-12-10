
"""Entraîne et sauvegarde TOUS les modèles (E4) dans models/.

Usage:
    python -m src.save_all_models
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.svm import SVC

from .config import DATASET_DIR, PROJECT_ROOT, RANDOM_STATE, LABEL_NAMES
from .data_loader import load_power_features
from .classic_models import get_models


def main():
    print("=== Chargement des données ===")
    X, y, groups, feature_names = load_power_features(DATASET_DIR)
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]} | Sujets: {len(np.unique(groups))}")
    if X.shape[0] == 0:
        print("ERREUR: dataset introuvable/vide.")
        return 1

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load existing LOSO results to rank models
    summary_path = PROJECT_ROOT / "results" / "results_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    models = get_models(random_state=RANDOM_STATE)
    saved = []

    for name, base_model in models.items():
        print(f"  Entraînement final: {name} ...")
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(base_model))])
        pipe.fit(X, y)
        path = models_dir / f"{name}.joblib"
        joblib.dump({
            "model": pipe,
            "model_name": name,
            "feature_names": feature_names,
            "label_names": LABEL_NAMES,
            "classes": [0, 1],
            "loso_balanced_accuracy": summary.get(name, {}).get("balanced_accuracy"),
        }, path)
        saved.append((name, path))

    # SVM + selection MI (E3)
    print("  Entraînement final: SVM_MI_top20 ...")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(mutual_info_classif, k=min(20, X.shape[1]))),
        ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X, y)
    path = models_dir / "SVM_MI_top20.joblib"
    joblib.dump({
        "model": pipe,
        "model_name": "SVM_MI_top20",
        "feature_names": feature_names,
        "label_names": LABEL_NAMES,
        "classes": [0, 1],
        "loso_balanced_accuracy": summary.get("SVM_MI_top20", {}).get("balanced_accuracy"),
    }, path)
    saved.append(("SVM_MI_top20", path))

    # Best model = highest BA in summary (fallback RandomForest)
    best_name = summary.get("best_model")
    if not best_name:
        scores = {k: v.get("balanced_accuracy", 0) for k, v in summary.items() if isinstance(v, dict) and "balanced_accuracy" in v}
        best_name = max(scores, key=scores.get) if scores else "RandomForest"
    src_path = models_dir / f"{best_name}.joblib"
    if src_path.exists():
        import shutil
        shutil.copyfile(src_path, models_dir / "best_model.joblib")
        print(f"  best_model.joblib = {best_name}")

    print("\nModèles sauvegardés dans:", models_dir)
    for name, p in saved:
        ba = summary.get(name, {}).get("balanced_accuracy")
        ba_txt = f"BA LOSO={ba:.3f}" if isinstance(ba, (int, float)) else "BA LOSO=n/a"
        print(f"  - {p.name:<28} {ba_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
