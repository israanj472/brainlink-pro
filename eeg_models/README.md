# Modèles d'IA — BrainLink Pro

Ce dossier contient **un fichier Python par modèle**. Tous les modèles
classiques sont réellement entraînés et évalués sur les données EEG du projet.
Les deux CNN sont implémentés mais **non entraînés** : aucune métrique ne leur
est attribuée.

## Organisation

| Fichier | Modèle | Entraîné | Balanced accuracy LOSO |
|---|---|---|---|
| `random_forest.py` | Forêt aléatoire (300 arbres) | oui | **0,690** |
| `xgboost_model.py` | XGBoost (gradient boosting) | oui | 0,681 |
| `svm_rbf.py` | SVM noyau RBF | oui | 0,670 |
| `logistic_regression.py` | Régression logistique | oui | 0,667 |
| `knn.py` | K plus proches voisins (k=7) | oui | 0,663 |
| `svm_mi_top20.py` | SVM + sélection MI (20 variables) | oui | 0,656 |
| `mlp.py` | Perceptron multicouche 62→64→32→2 | oui | 0,647 |
| `cnn1d.py` | CNN 1D sur signal brut | **non** | — |
| `cnn2d_logstft.py` | CNN 2D sur spectrogrammes Log-STFT | **non** | — |

Les valeurs ci-dessus proviennent de `results/results_summary.json`
(93 sujets, 558 essais, validation Leave-One-Subject-Out).

## Fichiers d'infrastructure

- `common.py` : chargement des données, cache, évaluation LOSO, métriques,
  sauvegarde des modèles au format attendu par l'interface web.
- `train_all.py` : entraîne et évalue tous les modèles classiques.
- `predict.py` : prédit un fichier `.xlsx` en ligne de commande.

## Entrées et sorties

### Modèles classiques (7)

- **Entrée** : vecteur de 62 caractéristiques par essai
  - moyenne, écart-type, min, max, énergie des 8 bandes ;
  - puissances relatives des 8 bandes ;
  - 6 ratios spectraux (`beta/alpha`, `theta/beta`, `alpha/theta`, etc.) ;
  - statistiques Attention et Méditation (moyenne, écart-type, min, max).
- **Sortie** : classe `0 = Repos calme` ou `1 = Concentration`, plus une
  probabilité quand le modèle le permet.
- **Prédiction d'un fichier** : vote majoritaire des 3 essais.

### CNN (2)

- **CNN 1D** : tenseur `(1, 7680)` — signal brut recadré à 15 s, normalisé.
- **CNN 2D** : tenseur `(1, 64, 64)` — spectrogramme Log-STFT normalisé.
- **Sortie** : 2 logits, convertis en classe par `argmax`.

## Commandes

```powershell
# Depuis la racine du projet
python -m eeg_models.train_all                 # tous les modèles classiques
python -m eeg_models.train_all --models RandomForest SVM_RBF
python -m eeg_models.random_forest             # un seul modèle
python -m eeg_models.predict --file "C:\...\P01_Concentration.xlsx"
python -m eeg_models.predict --file "..." --model RandomForest

# CNN (non lancés dans les résultats affichés)
python -m eeg_models.cnn1d --epochs 2 --max-subjects 8
python -m eeg_models.cnn2d_logstft --epochs 2 --max-subjects 8
```

## Métriques calculées

À chaque pli LOSO, le sujet de test est totalement exclu de l'entraînement.
Les métriques globales sont calculées sur les prédictions agrégées :

- **Accuracy** : proportion de bonnes prédictions.
- **Balanced accuracy** : moyenne des rappels des deux classes (critère principal).
- **Precision / Recall macro** : moyenne non pondérée des deux classes.
- **Sensibilité** : rappel de la classe Concentration.
- **Spécificité** : rappel de la classe Repos calme.
- **F1-score macro** : moyenne harmonique précision/rappel.
- **MCC** : coefficient de Matthews, robuste au déséquilibre.
- **Matrice de confusion** : [[TN, FP], [FN, TP]].

## Lien avec le site web

`webapp/analytics.py` charge les bundles `models/*.joblib` et expose :

- `GET /api/models` : catalogue et métriques ;
- `GET /api/predict-participant?participant=P01&classe=Concentration&model=best_model` ;
- `POST /api/predict-file` : import d'un `.xlsx`.

Le site ne réimplémente aucun modèle : il appelle les mêmes bibliothèques
scikit-learn que `train_all.py`, sur les mêmes fichiers de caractéristiques.

## Limites

- Les scores Attention/Méditation proviennent du firmware du casque ; ce ne sont
  pas des mesures cliniques.
- La classification inter-sujets reste difficile : la meilleure balanced
  accuracy est de 0,690, ce qui doit être présenté comme un résultat honnête,
  pas comme une performance médicale.
- Les CNN n'ont pas été entraînés : le code est fourni pour prolonger le projet,
  pas pour revendiquer des résultats.
