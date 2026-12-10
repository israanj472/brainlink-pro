"""
Modèle 2 — XGBoost (gradient boosting)
======================================
Famille : boosting d'arbres peu profonds avec régularisation.

Principe
--------
Les arbres sont construits séquentiellement : chaque nouvel arbre corrige les
erreurs résiduelles des précédents. `max_depth=4`, `learning_rate=0.05`,
`subsample=0.9` et `reg_lambda=1.0` contrôlent la capacité du modèle.

Entrée  : vecteur de 62 caractéristiques EEG.
Sortie  : classe binaire + probabilités.
Intérêt : souvent très performant sur données tabulaires, mais plus sensible
          aux hyperparamètres qu'une forêt aléatoire.

Exécution :
    python -m eeg_models.xgboost_model
"""
from __future__ import annotations

from src.config import RANDOM_STATE


def build_model():
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


if __name__ == "__main__":
    from eeg_models.common import run_single

    run_single("XGBoost", build_model)
