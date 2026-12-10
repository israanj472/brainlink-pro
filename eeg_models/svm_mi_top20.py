"""
Modèle 7 — SVM + sélection de variables par information mutuelle
================================================================
Famille : SVM RBF précédé d'une sélection univariée (expérience E3 du sujet).

Principe
--------
`SelectKBest(mutual_info_classif, k=20)` conserve les 20 caractéristiques les
plus informatives, puis un SVM RBF est entraîné sur cet espace réduit.
Point crucial : la sélection est ajustée **à l'intérieur de chaque pli LOSO**,
uniquement sur les sujets d'entraînement, pour éviter toute fuite de données.

Entrée  : 62 caractéristiques → 20 sélectionnées.
Sortie  : classe binaire.
Intérêt : réduit le bruit et le coût de calcul ; sert de comparaison directe
          avec le SVM utilisant les 62 variables.

Exécution :
    python -m eeg_models.svm_mi_top20
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from sklearn.svm import SVC

    return SVC(kernel="rbf", C=2.0, gamma="scale", random_state=RANDOM_STATE)


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("SVM_MI_top20", build_model, feature_selection_k=20)
