"""
Modèle 5 — K plus proches voisins (KNN)
=======================================
Famille : apprentissage basé sur les instances (non paramétrique).

Principe
--------
Un essai est classé par le vote pondéré de ses 7 plus proches voisins dans
l'espace des 62 caractéristiques normalisées. La pondération par l'inverse
de la distance donne plus de poids aux voisins les plus proches.

Entrée  : 62 caractéristiques normalisées.
Sortie  : classe binaire + probabilités (fréquences pondérées).
Intérêt : référence non paramétrique, utile pour vérifier la structure locale
          des données. Sensible à la malédiction de la dimension.

Exécution :
    python -m eeg_models.knn
"""
from __future__ import annotations


def build_model():
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(n_neighbors=7, weights="distance")


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("KNN", build_model)
