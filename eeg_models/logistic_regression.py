"""
Modèle 4 — Régression logistique
================================
Famille : modèle linéaire généralisé (référence interprétable).

Principe
--------
La régression logistique modélise la probabilité d'appartenir à la classe
Concentration par une fonction sigmoïde appliquée à une combinaison linéaire
des caractéristiques. Le solveur L-BFGS minimise la log-vraisemblance
régularisée L2 (`C=1.0`).

Entrée  : 62 caractéristiques normalisées.
Sortie  : classe binaire + probabilités calibrées.
Intérêt : baseline simple et stable ; coefficients directement interprétables
          comme poids des bandes de fréquence.

Exécution :
    python -m eeg_models.logistic_regression
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("LogisticRegression", build_model)
