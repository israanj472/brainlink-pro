"""
Modèle 3 — SVM à noyau RBF
==========================
Famille : machine à vecteurs de support, noyau gaussien.

Principe
--------
Le SVM cherche l'hyperplan de marge maximale séparant les deux classes.
Le noyau RBF projette implicitement les données dans un espace de grande
dimension, ce qui autorise une frontière non linéaire. `C=2.0` règle le
compromis marge / erreurs, `gamma="scale"` adapte la largeur du noyau.

Entrée  : 62 caractéristiques normalisées (StandardScaler dans chaque pli LOSO).
Sortie  : classe binaire (decision_function ; probabilités optionnelles).
Intérêt : excellent compromis biais/variance sur de petits jeux de données.

Exécution :
    python -m eeg_models.svm_rbf
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from sklearn.svm import SVC

    return SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        probability=False,
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("SVM_RBF", build_model)
