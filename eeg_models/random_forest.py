"""
Modèle 1 — Forêt aléatoire (Random Forest)
==========================================
Famille : ensemble d'arbres de décision (bagging + sous-espaces aléatoires).

Principe
--------
300 arbres sont entraînés en parallèle sur des échantillons bootstrap des essais
et des sous-ensembles aléatoires de caractéristiques. La prédiction est le vote
majoritaire des arbres. `min_samples_leaf=2` limite le sur-apprentissage,
ce qui est important avec seulement 558 essais.

Entrée  : vecteur de 62 caractéristiques EEG (bandes, ratios, Attention/Méditation).
Sortie  : classe 0 (Repos calme) ou 1 (Concentration) + probabilités.
Intérêt : robuste, peu sensible à l'échelle, gère les interactions non linéaires.

Exécution :
    python -m eeg_models.random_forest
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("RandomForest", build_model)
