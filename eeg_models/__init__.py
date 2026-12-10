# Package eeg_models — un fichier Python par modèle d'IA.
"""
Chaque module expose :

    build_model() -> estimateur scikit-learn configuré

et peut être exécuté seul pour reproduire son évaluation LOSO :

    python -m eeg_models.random_forest

Le module `common` centralise le chargement des données, la validation
Leave-One-Subject-Out, le calcul des métriques et la sauvegarde des modèles.
"""
