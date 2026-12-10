"""
Inférence en ligne de commande
==============================
Prédit l'état (Repos calme / Concentration) d'un fichier Excel BrainLink Pro.

Usage :
    python -m eeg_models.predict --file "C:\\...\\P01_Concentration.xlsx"
    python -m eeg_models.predict --file "..." --model RandomForest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_NAMES  # noqa: E402
from src.data_loader import extract_features_from_record, load_single_xlsx  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"


def predict_file(path: Path, model_file: str = "best_model") -> dict:
    import joblib
    import numpy as np

    bundle_path = MODELS_DIR / (model_file if model_file.endswith(".joblib") else model_file + ".joblib")
    if not bundle_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {bundle_path}")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    record = load_single_xlsx(path)
    X = extract_features_from_record(record, bundle["feature_names"])
    preds = model.predict(X).astype(int)
    labels = bundle.get("label_names", LABEL_NAMES)

    probas = None
    if hasattr(model, "predict_proba"):
        try:
            probas = model.predict_proba(X)
        except Exception:
            probas = None

    votes = {0: 0, 1: 0}
    for p in preds:
        votes[int(p)] += 1
    majority = max(votes, key=votes.get)

    return {
        "file": path.name,
        "model": bundle.get("model_name", model_file),
        "prediction": int(majority),
        "label": labels[int(majority)],
        "votes": votes,
        "trials": [
            {
                "essai": i + 1,
                "label": labels[int(p)],
                "probabilite": float(np.max(probas[i])) if probas is not None else None,
            }
            for i, p in enumerate(preds)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prédiction EEG sur un fichier .xlsx")
    parser.add_argument("--file", required=True, help="Chemin du fichier Excel BrainLink Pro")
    parser.add_argument("--model", default="best_model", help="Nom du modèle dans models/")
    args = parser.parse_args()

    result = predict_file(Path(args.file), args.model)
    print("=" * 58)
    print(f"  Fichier   : {result['file']}")
    print(f"  Modèle    : {result['model']}")
    print(f"  Prédiction: {result['label']}")
    print(f"  Votes     : repos={result['votes'][0]} · concentration={result['votes'][1]}")
    print("-" * 58)
    for t in result["trials"]:
        proba = f"{t['probabilite'] * 100:5.1f} %" if t["probabilite"] is not None else "   —   "
        print(f"  Essai {t['essai']} : {t['label']:<14} {proba}")
    print("=" * 58)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
