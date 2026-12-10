"""
Prédiction en temps réel à partir du casque BrainLink Pro
=========================================================

Le casque fournit environ un paquet de puissances de bandes par seconde.
La fenêtre glissante de 10 s reproduit exactement les conditions d'un essai du
dataset (10 s par essai). Les 62 caractéristiques sont construites avec la même
fonction que pour les fichiers Excel (:func:`src.data_loader.extract_features_from_record`),
puis le modèle ``.joblib`` déployé produit la classe et, si disponible, la
probabilité.

Aucune valeur n'est inventée : tant que la fenêtre ne contient pas assez de
paquets, la fonction retourne ``ready = False``.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import BANDES, LABEL_NAMES
from src.data_loader import extract_features_from_record

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

MIN_POWER_PACKETS = 4
WINDOW_SECONDS = 10.0


class LivePredictor:
    """Charge les modèles une seule fois et prédit sur une fenêtre glissante."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._lock = threading.RLock()
        self._bundles: Dict[str, dict] = {}
        self._cache_key = None
        self._cache_value: Optional[Dict] = None

    # ------------------------------------------------------------------
    def _bundle(self, model_file: str) -> Optional[dict]:
        with self._lock:
            if model_file in self._bundles:
                return self._bundles[model_file]
        path = self.models_dir / (model_file if model_file.endswith(".joblib") else model_file + ".joblib")
        if not path.exists():
            return None
        import joblib

        try:
            bundle = joblib.load(path)
        except Exception:
            return None
        with self._lock:
            self._bundles[model_file] = bundle
        return bundle

    def available_models(self) -> Dict[str, str]:
        out = {}
        for path in sorted(self.models_dir.glob("*.joblib")):
            try:
                import joblib

                bundle = joblib.load(path)
                out[path.stem] = bundle.get("model_name", path.stem)
            except Exception:
                continue
        return out

    # ------------------------------------------------------------------
    def predict(
        self,
        power_rows,
        attention_values,
        meditation_values,
        model_file: str = "best_model",
        min_packets: int = MIN_POWER_PACKETS,
        window_seconds: float = WINDOW_SECONDS,
    ) -> Dict:
        """Prédit l'état à partir des paquets de bandes de la fenêtre."""
        n_packets = len(power_rows)
        if n_packets < min_packets:
            return {
                "ready": False,
                "reason": f"Fenêtre en cours : {n_packets}/{min_packets} paquets de bandes",
                "n_packets": n_packets,
                "window_seconds": window_seconds,
            }

        bundle = self._bundle(model_file)
        if bundle is None:
            return {"ready": False, "reason": f"Modèle introuvable : {model_file}", "n_packets": n_packets}

        # Évite de recalculer plusieurs fois la même fenêtre (polling 600 ms).
        key = (model_file, n_packets, tuple(int(v) for v in power_rows[-1]))
        with self._lock:
            if self._cache_key == key and self._cache_value is not None:
                return self._cache_value

        model = bundle["model"]
        feature_names = bundle["feature_names"]
        labels = bundle.get("label_names", LABEL_NAMES)

        power_df = pd.DataFrame(power_rows, columns=BANDES)
        power_df.insert(0, "Essai", 1)

        ind_rows = []
        for v in attention_values:
            ind_rows.append({"Essai": 1, "Indicateur": "Attention", "Valeur": float(v)})
        for v in meditation_values:
            ind_rows.append({"Essai": 1, "Indicateur": "Meditation", "Valeur": float(v)})
        ind_df = pd.DataFrame(ind_rows, columns=["Essai", "Indicateur", "Valeur"])

        record = {"power": power_df, "ind": ind_df}
        X = extract_features_from_record(record, feature_names)
        prediction = int(model.predict(X)[0])

        proba = None
        classes = [0, 1]
        if hasattr(model, "predict_proba"):
            try:
                proba = np.asarray(model.predict_proba(X))[0]
                clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
                if clf is not None and hasattr(clf, "classes_"):
                    classes = [int(c) for c in clf.classes_]
            except Exception:
                proba = None

        result = {
            "ready": True,
            "prediction": prediction,
            "label": labels.get(prediction, str(prediction)),
            "confidence": float(np.max(proba)) if proba is not None else None,
            "proba": (
                {str(c): float(proba[i]) for i, c in enumerate(classes)}
                if proba is not None
                else None
            ),
            "model_file": model_file,
            "model_name": bundle.get("model_name", model_file),
            "model_ba": bundle.get("loso_balanced_accuracy"),
            "n_packets": n_packets,
            "window_seconds": window_seconds,
        }
        with self._lock:
            self._cache_key = key
            self._cache_value = result
        return result


predictor = LivePredictor()
