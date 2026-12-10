"""
Modèle 6 — Perceptron multicouche (MLP)
=======================================
Famille : réseau de neurones artificiel entièrement connecté.

Principe
--------
Architecture 62 → 64 → 32 → 2 avec activation ReLU, optimiseur Adam et
régularisation L2 (`alpha=1e-3`). Le réseau apprend une frontière non linéaire
par rétropropagation du gradient de l'entropie croisée.

Entrée  : 62 caractéristiques normalisées.
Sortie  : classe binaire + probabilités (softmax).
Intérêt : plus expressif qu'un modèle linéaire, mais nécessite plus de données
          et un réglage soigné pour éviter le sur-apprentissage.

Exécution :
    python -m eeg_models.mlp
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=1e-3,
        max_iter=800,
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("MLP", build_model)
