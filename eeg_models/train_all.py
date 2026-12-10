"""
Entraînement et évaluation de tous les modèles classiques
=========================================================
Reproduit exactement le protocole du projet :

  1. chargement des 62 caractéristiques EEG réelles ;
  2. évaluation Leave-One-Subject-Out de chaque modèle ;
  3. sauvegarde du modèle final dans models/<Nom>.joblib ;
  4. écriture des métriques dans eeg_models/results_models.json.

Usage :
    python -m eeg_models.train_all                  # tous les modèles
    python -m eeg_models.train_all --models RandomForest SVM_RBF
    python -m eeg_models.train_all --refresh        # relit les Excel
    python -m eeg_models.train_all --no-save        # évaluation seule
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, Tuple

from eeg_models.common import METRIC_KEYS, RESULTS_JSON, load_dataset, print_report, run_single

MODEL_REGISTRY: Dict[str, Tuple[str, object, int | None]] = {
    "SVM_RBF": ("eeg_models.svm_rbf", "build_model", None),
    "RandomForest": ("eeg_models.random_forest", "build_model", None),
    "KNN": ("eeg_models.knn", "build_model", None),
    "LogisticRegression": ("eeg_models.logistic_regression", "build_model", None),
    "MLP": ("eeg_models.mlp", "build_model", None),
    "XGBoost": ("eeg_models.xgboost_model", "build_model", None),
    "SVM_MI_top20": ("eeg_models.svm_mi_top20", "build_model", 20),
}


def _load_builder(module_name: str, attr: str):
    import importlib

    module = importlib.import_module(module_name)
    return getattr(module, attr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Entraînement LOSO de tous les modèles EEG")
    parser.add_argument("--models", nargs="*", default=list(MODEL_REGISTRY),
                        choices=list(MODEL_REGISTRY))
    parser.add_argument("--refresh", action="store_true", help="Relire les fichiers Excel")
    parser.add_argument("--no-save", action="store_true", help="Ne pas sauvegarder les modèles")
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Limiter le nombre de sujets (test rapide)")
    args = parser.parse_args()

    X, y, groups, feature_names = load_dataset(refresh=args.refresh)
    if args.max_subjects:
        keep = sorted(set(groups.tolist()))[: args.max_subjects]
        mask = [g in keep for g in groups]
        X, y, groups = X[mask], y[mask], groups[mask]

    print(f"Dataset : {X.shape[0]} essais · {X.shape[1]} features · {len(set(groups.tolist()))} sujets\n")

    summary = {}
    t_all = time.time()
    for name in args.models:
        module_name, attr, k = MODEL_REGISTRY[name]
        builder = _load_builder(module_name, attr)
        res = run_single(name, builder, feature_selection_k=k, save=not args.no_save)
        summary[name] = {
            **{key: res["global"][key] for key in METRIC_KEYS},
            "n_subjects": res["n_subjects"],
            "mean_subject_balanced_accuracy": res["mean_subject_balanced_accuracy"],
            "std_subject_balanced_accuracy": res["std_subject_balanced_accuracy"],
            "time_seconds": res["time_seconds"],
            "confusion_matrix": [
                [res["global"]["tn"], res["global"]["fp"]],
                [res["global"]["fn"], res["global"]["tp"]],
            ],
        }

    print("\n" + "=" * 70)
    print("  RÉCAPITULATIF — Balanced Accuracy LOSO")
    print("=" * 70)
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["balanced_accuracy"]):
        print(f"  {name:<22} BA={s['balanced_accuracy']:.4f}  "
              f"F1={s['f1_macro']:.4f}  MCC={s['mcc']:.4f}")
    print("=" * 70)
    print(f"Durée totale : {time.time() - t_all:.1f} s")
    print(f"Métriques : {RESULTS_JSON}")

    if RESULTS_JSON.exists():
        try:
            print(f"Fichier existant : {json.loads(RESULTS_JSON.read_text(encoding='utf-8')).keys()}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
