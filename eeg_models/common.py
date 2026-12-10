"""
eeg_models.common
=================
Utilitaires partagés par tous les modèles d'IA du projet BrainLink Pro.

Responsabilités :
  - charger les 62 caractéristiques EEG réelles depuis les fichiers Excel ;
  - évaluer un modèle en Leave-One-Subject-Out (LOSO) sans fuite ;
  - ajuster le modèle final sur l'ensemble des données et le sauvegarder ;
  - afficher un rapport de métriques reproductible.

Aucune donnée n'est simulée : tout provient de `src.config.DATASET_DIR`.

Utilisation typique depuis un module modèle :

    from eeg_models.common import run_single
    from eeg_models.random_forest import build_model

    if __name__ == "__main__":
        run_single("RandomForest", build_model)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# Racine du projet : .../Projet_Etudiant_Classification_EEG_Methode_Simple
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_DIR, LABEL_NAMES, RANDOM_STATE  # noqa: E402
from src.data_loader import load_power_features  # noqa: E402
from src.classic_models import evaluate_model_loso, evaluate_feature_selection_loso  # noqa: E402
from src.preprocess import compute_metrics  # noqa: E402

CACHE_PATH = PROJECT_ROOT / "eeg_models" / ".cache_features.npz"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_JSON = PROJECT_ROOT / "eeg_models" / "results_models.json"

METRIC_KEYS = [
    "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
    "sensitivity", "specificity", "f1_macro", "mcc",
]


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def load_dataset(refresh: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Charge (ou recharge depuis le cache) X, y, groups, feature_names.

    - X : (558, 62) caractéristiques EEG
    - y : (558,) 0 = Repos calme, 1 = Concentration
    - groups : (558,) identifiant participant (P01, P02, ...)
    - feature_names : noms ordonnés des 62 colonnes
    """
    if CACHE_PATH.exists() and not refresh:
        data = np.load(CACHE_PATH, allow_pickle=True)
        return data["X"], data["y"], data["groups"], list(data["feature_names"])

    print(f"Chargement des fichiers Excel depuis : {DATASET_DIR}")
    X, y, groups, feature_names = load_power_features(DATASET_DIR)
    if X.size == 0:
        raise RuntimeError(
            "Aucune donnée chargée. Vérifier DATASET_DIR dans src/config.py."
        )
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH, X=X, y=y, groups=np.asarray(groups, dtype=object),
        feature_names=np.asarray(feature_names, dtype=object),
    )
    print(f"Cache écrit : {CACHE_PATH}")
    return X, y, groups, feature_names


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    feature_selection_k: Optional[int] = None,
) -> Dict:
    """Évalue un modèle en LOSO.

    Si `feature_selection_k` est fourni, une sélection Mutual Information est
    ajustée à l'intérieur de chaque pli (aucune fuite), puis appliquée au test.
    """
    if feature_selection_k:
        return evaluate_feature_selection_loso(X, y, groups, k=feature_selection_k, random_state=RANDOM_STATE)
    return evaluate_model_loso(model, X, y, groups, scale=True)


def print_report(name: str, result: Dict) -> None:
    g = result["global"]
    print("\n" + "=" * 66)
    print(f"  {name} — évaluation Leave-One-Subject-Out")
    print("=" * 66)
    print(f"  Sujets évalués          : {result['n_subjects']}")
    print(f"  Balanced accuracy       : {g['balanced_accuracy']:.4f}")
    print(f"  Accuracy                : {g['accuracy']:.4f}")
    print(f"  Précision macro         : {g['precision_macro']:.4f}")
    print(f"  Rappel macro            : {g['recall_macro']:.4f}")
    print(f"  Sensibilité             : {g['sensitivity']:.4f}")
    print(f"  Spécificité             : {g['specificity']:.4f}")
    print(f"  F1-score macro          : {g['f1_macro']:.4f}")
    print(f"  MCC                     : {g['mcc']:.4f}")
    print(f"  BA moyenne par sujet    : {result['mean_subject_balanced_accuracy']:.4f}"
          f" ± {result['std_subject_balanced_accuracy']:.4f}")
    print(f"  Temps d'évaluation      : {result['time_seconds']:.1f} s")
    cm = np.array([[g["tn"], g["fp"]], [g["fn"], g["tp"]]])
    print("  Matrice de confusion (lignes=réel, colonnes=prédit) :")
    print(f"      Repos          {cm[0, 0]:>5} {cm[0, 1]:>5}")
    print(f"      Concentration  {cm[1, 0]:>5} {cm[1, 1]:>5}")
    print("=" * 66 + "\n")


# ---------------------------------------------------------------------------
# Sauvegarde du modèle final
# ---------------------------------------------------------------------------
def save_final_model(
    model,
    name: str,
    feature_names: List[str],
    *,
    feature_selection_k: Optional[int] = None,
    ba: Optional[float] = None,
) -> Path:
    """Ajuste le modèle sur toutes les données et sauvegarde un bundle joblib.

    Le bundle contient exactement les clés attendues par l'interface
    (`webapp/analytics.py` et `src/gui.py`) :
        model, model_name, feature_names, label_names, classes,
        loso_balanced_accuracy.
    """
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, _, _ = load_dataset()
    steps = [("scaler", StandardScaler())]
    if feature_selection_k:
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        steps.append(("select", SelectKBest(mutual_info_classif, k=min(feature_selection_k, X.shape[1]))))
    steps.append(("clf", model))
    pipe = Pipeline(steps)
    pipe.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(
        {
            "model": pipe,
            "model_name": name,
            "feature_names": feature_names,
            "label_names": LABEL_NAMES,
            "classes": [0, 1],
            "loso_balanced_accuracy": ba,
        },
        path,
    )
    print(f"Modèle final sauvegardé : {path}")
    return path


def _write_result(name: str, result: Dict) -> None:
    payload = {}
    if RESULTS_JSON.exists():
        try:
            payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    g = result["global"]
    payload[name] = {
        **{k: g[k] for k in METRIC_KEYS},
        "confusion_matrix": [[g["tn"], g["fp"]], [g["fn"], g["tp"]]],
        "n_subjects": result["n_subjects"],
        "mean_subject_balanced_accuracy": result["mean_subject_balanced_accuracy"],
        "std_subject_balanced_accuracy": result["std_subject_balanced_accuracy"],
        "time_seconds": result["time_seconds"],
    }
    RESULTS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Exécution autonome d'un modèle
# ---------------------------------------------------------------------------
def run_single(
    name: str,
    build_fn: Callable[[], object],
    *,
    feature_selection_k: Optional[int] = None,
    save: bool = True,
    refresh: bool = False,
) -> Dict:
    """Pipeline complet pour un modèle : données → LOSO → modèle final → JSON."""
    X, y, groups, feature_names = load_dataset(refresh=refresh)
    print(f"Dataset : {X.shape[0]} essais · {X.shape[1]} features · {len(np.unique(groups))} sujets")
    model = build_fn()
    t0 = time.time()
    result = evaluate(model, X, y, groups, feature_selection_k=feature_selection_k)
    print_report(name, result)
    _write_result(name, result)
    if save:
        save_final_model(
            build_fn(), name, feature_names,
            feature_selection_k=feature_selection_k,
            ba=result["global"]["balanced_accuracy"],
        )
    print(f"Durée totale : {time.time() - t0:.1f} s")
    return result


def predict_record(record: Dict, model_file: str = "best_model") -> Dict:
    """Prédit un enregistrement dict (sortie de src.data_loader.load_single_xlsx)."""
    import joblib
    from src.data_loader import extract_features_from_record

    path = MODELS_DIR / (model_file if model_file.endswith(".joblib") else model_file + ".joblib")
    bundle = joblib.load(path)
    model = bundle["model"]
    X = extract_features_from_record(record, bundle["feature_names"])
    preds = model.predict(X).astype(int)
    labels = bundle.get("label_names", LABEL_NAMES)
    votes = {0: 0, 1: 0}
    for p in preds:
        votes[int(p)] = votes.get(int(p), 0) + 1
    majority = max(votes, key=votes.get)
    return {
        "label": labels[majority],
        "votes": votes,
        "trials": [int(p) for p in preds],
        "n_trials": len(preds),
    }
