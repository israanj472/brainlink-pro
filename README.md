# BrainLink Pro — Classification EEG & tableau de bord d'intelligence artificielle

Projet universitaire de classification de deux états mentaux à partir d'un casque
EEG **BrainLink Pro** :

- **Repos calme** (classe 0)
- **Concentration** (classe 1)

Le projet réunit quatre briques :

1. **Acquisition MATLAB** des signaux et export au format Excel multi-feuilles.
2. **Traitement Python** : nettoyage, extraction de 62 caractéristiques, Log-STFT.
3. **Modèles d'IA** réellement entraînés et évalués en Leave-One-Subject-Out.
4. **Dashboard web** Flask + Plotly (identité visuelle *Dark Emerald*) et
   interface de bureau Tkinter.
5. **Mode temps réel** : connexion Bluetooth Low Energy directe au casque
   BrainLink Pro, sans passer par MATLAB ni par un fichier Excel.

> Toutes les valeurs affichées dans le dashboard proviennent des fichiers réels du
> dataset et des résultats d'évaluation réellement produits. Aucune donnée n'est simulée.

> **Site en ligne :** <https://brainlink-pro.onrender.com> — hébergé gratuitement
> sur Render, source publique sur
> <https://github.com/israanj472/brainlink-pro>.

---

## 1. Résultats réels (validation LOSO)

93 participants · 558 essais · 512 Hz · 62 caractéristiques.

| Modèle | Balanced accuracy | Accuracy | F1 macro | MCC |
|---|---:|---:|---:|---:|
| **Random Forest** (déployé) | **0,690** | 0,690 | 0,690 | 0,381 |
| XGBoost | 0,681 | 0,681 | 0,681 | 0,363 |
| SVM RBF | 0,670 | 0,670 | 0,668 | 0,344 |
| Régression logistique | 0,667 | 0,667 | 0,666 | 0,336 |
| KNN (k=7) | 0,663 | 0,663 | 0,653 | 0,346 |
| SVM + sélection MI (top 20) | 0,656 | 0,656 | 0,656 | 0,313 |
| MLP 62→64→32→2 | 0,647 | 0,647 | 0,647 | 0,294 |

Matrice de confusion du meilleur modèle (lignes = réel, colonnes = prédit) :

```
                  Repos prédit   Concentration prédite
Repos réel            182                97
Concentration réel     76               203
```

Les CNN 1D et 2D sont **implémentés mais non entraînés** : aucune métrique ne leur
est associée. Le détail est dans [`eeg_models/README.md`](eeg_models/README.md).

---

## 2. Structure du projet

```
Projet_Etudiant_Classification_EEG_Methode_Simple/
├── src/                          # Cœur scientifique historique
│   ├── config.py                 # Chemins, bandes, paramètres STFT
│   ├── data_loader.py            # Lecture des .xlsx + 62 features
│   ├── preprocess.py             # Splits LOSO + métriques
│   ├── stft_features.py          # Log-STFT / spectrogrammes
│   ├── classic_models.py         # Modèles + évaluation LOSO
│   ├── train.py                  # Entraînement, rapport, figures
│   ├── save_all_models.py        # Sauvegarde des 7 modèles déployés
│   ├── thinkgear.py              # Décodeur des paquets ThinkGear (BLE)
│   ├── brainlink.py              # Client Bluetooth Low Energy du casque
│   ├── live.py                   # Prédiction sur fenêtre glissante
│   ├── live_gui.py               # Fenêtre Tkinter temps réel
│   └── gui.py                    # Interface Tkinter
├── eeg_models/                   # Un fichier Python par modèle d'IA
│   ├── common.py                 # Données, LOSO, métriques, sauvegarde
│   ├── random_forest.py          # + xgboost_model.py, svm_rbf.py, ...
│   ├── cnn1d.py                  # CNN signal brut (non entraîné)
│   ├── cnn2d_logstft.py          # CNN Log-STFT (non entraîné)
│   ├── train_all.py              # Entraînement de tous les modèles
│   ├── predict.py                # Inférence CLI sur un .xlsx
│   └── README.md                 # Explication détaillée des modèles
├── webapp/                       # Dashboard web (Flask)
│   ├── app.py                    # Routes HTML + API JSON
│   ├── analytics.py              # Accès aux données et aux modèles
│   ├── templates/                # 9 pages Jinja2
│   └── static/                   # CSS Dark Emerald, JS, Plotly local
├── models/                       # Modèles .joblib entraînés
├── results/                      # Métriques et figures réelles
├── data/                         # Dataset embarqué pour le déploiement en ligne
├── deploy/                       # Publication et déploiement
│   ├── publier_github.py         # Crée le dépôt GitHub et pousse le projet
│   ├── connexion_github.py       # Connexion GitHub par code à usage unique
│   ├── publier_source.py         # Miroir Hugging Face (facultatif)
│   ├── deploy_render.py          # Création du service via l'API Render (option)
│   ├── .github_token             # Jeton local (non publié, à révoquer)
│   └── .hf_token                 # Jeton local (non publié)
├── Dockerfile                    # Image Linux du site (Gunicorn, port $PORT)
├── render.yaml                   # Configuration Render (plan Free, Docker)
├── requirements-deploy.txt
├── requirements.txt
├── Lancer_Site_BrainLink.bat
└── README.md
```

---

## 3. Installation

```powershell
cd "C:\Users\USER\Documents\Projet par défaut\Projet_Etudiant_Classification_EEG_Methode_Simple"
python -m pip install -r requirements.txt
```

Les chemins du dataset et du dossier de test sont définis dans `src/config.py` :

```python
DATASET_DIR = Path(r"C:\Users\USER\Downloads\Dataset_BrainLinkPro (1)\Dataset_BrainLinkPro")
TEST_DIR    = Path(r"C:\Users\USER\Downloads\Test")
```

Structure attendue :

```
Dataset_BrainLinkPro/
├── Repos_calme/      Pxx_Repos_calme.xlsx
└── Concentration/    Pxx_Concentration.xlsx
```

Chaque fichier contient les feuilles `EEG_Brut`, `Puissance_Bandes`,
`Indicateurs` et `Metadonnees`, avec 3 essais par fichier.

---

## 4. Lancer le dashboard web

```powershell
python -m webapp.app
```

Puis ouvrir <http://127.0.0.1:5000>.

Ou double-cliquer sur `Lancer_Site_BrainLink.bat` (un raccourci est aussi créé
sur le Bureau).

Pages disponibles :

| Page | Contenu |
|---|---|
| **Vue d'ensemble** | KPIs, comparaison des modèles, bandes moyennes, pipeline |
| **Surveillance EEG** | Signal brut réel + spectrogramme Log-STFT |
| **Casque en direct** | Connexion Bluetooth du casque, signal, bandes, attention/méditation et prédiction en temps réel |
| **Activité cérébrale** | Puissances des 8 bandes, chronogramme, tableau |
| **Analyse de l'attention** | Évolution du score Attention, comparaison des classes |
| **Analyse de la méditation** | Évolution du score Méditation, comparaison des classes |
| **Modèles d'IA** | Fiches complètes : algorithme, hyperparamètres, entrée/sortie, métriques |
| **Résultats & prédictions** | Inférence sur un participant ou un fichier importé |
| **À propos** | Objectifs, méthode, technologies, limites |

L'API JSON est disponible sous `/api/...` (`overview`, `signal`, `spectrogram`,
`bands`, `indicators`, `models`, `results`, `predict-participant`, `predict-file`,
`live/scan`, `live/connect`, `live/disconnect`, `live/state`).

---

## 5. Lancer l'interface Tkinter

```powershell
python -m src.gui
```

1. Choisir un modèle dans la liste déroulante (7 modèles disponibles).
2. Ouvrir un fichier `.xlsx` du dataset ou du dossier `Test`.
3. Cliquer sur **Lancer la prédiction**.

L'interface affiche le signal, le Log-STFT, les bandes, Attention/Méditation,
la prédiction majoritaire et le détail par essai.

Le bouton **Casque en direct (Bluetooth)** ouvre une fenêtre dédiée au mode
temps réel (voir section suivante).

---

## 6. Mode temps réel avec le casque BrainLink Pro

### 6.1 Principe

Le casque est joint directement en **Bluetooth Low Energy**, sans MATLAB et sans
fichier Excel. Le module `src/brainlink.py` se connecte au service UART du
BrainLink Pro :

| Élément | UUID |
|---|---|
| Service UART | `6E400001-B5A3-F393-E0A9-E50E24DCCA9E` |
| Notification (TX casque → PC) | `6E400003-B5A3-F393-E0A9-E50E24DCCA9E` |
| Écriture (PC → casque) | `6E400002-B5A3-F393-E0A9-E50E24DCCA9E` |

Les paquets **ThinkGear** reçus sont décodés par `src/thinkgear.py` (mêmes codes
que `decodeThinkGear.m`) :

- `0x02` qualité du signal, `0x04` attention, `0x05` méditation,
  `0x16` clignement, `0x01` batterie ;
- `0x80` signal EEG brut (échantillons 512 Hz) ;
- `0x83` puissances des 8 bandes (Delta → Gamma).

### 6.2 Préparation

1. Charger le casque et l'allumer.
2. Activer le Bluetooth de l'ordinateur (Paramètres → Bluetooth et appareils).
3. **Fermer toute autre application connectée au casque** : MATLAB,
   l'application NeuroSky, une ancienne session Python… Le BrainLink Pro
   n'accepte qu'un seul client à la fois.
4. Au premier appairage, Windows peut proposer le périphérique : accepter.

### 6.3 Utilisation dans le site

1. Ouvrir la page **Casque en direct**.
2. Cliquer sur **Scanner** (environ 8 s) puis sélectionner `BrainLink_Pro`.
   Si le nom n'apparaît pas, saisir directement son adresse BLE
   (ex. `CC3616327DD4`, avec ou sans `:`) dans le champ prévu.
3. Cliquer sur **Connecter**.
4. Placer le capteur frontal, rester immobile : la qualité doit tendre vers `0`.
5. La prédiction démarre après **4 paquets de bandes** (environ 4 s) et se
   rafraîchit sur une fenêtre glissante de **10 s**, avec la même extraction des
   62 caractéristiques que l'entraînement.

### 6.4 Utilisation en Tkinter

Ouvrir `python -m src.gui`, puis **Casque en direct (Bluetooth)** : même scan,
même connexion, mêmes graphiques et même prédiction que le site.

### 6.5 Ligne de commande (diagnostic)

```powershell
python -m src.brainlink --scan                 # liste les appareils BLE
python -m src.brainlink --address CC3616327DD4 --monitor --duration 30
```

### 6.6 Dépannage

| Symptôme | Cause probable / solution |
|---|---|
| Le casque n'apparaît pas au scan | Casque éteint, batterie vide, ou Bluetooth Windows désactivé. |
| `Connexion impossible` | Une autre application monopolise le casque : la fermer. |
| Connecté mais aucun paquet | Attendre 5–10 s ; vérifier le contact du capteur frontal. |
| Qualité élevée / signal plat | Mauvaise pose du capteur ou peau trop sèche. |
| Prédiction « Fenêtre en cours » | Moins de 4 paquets de bandes reçus ; patienter. |

> Aucune donnée n'est simulée : hors connexion, la page reste explicitement à
> l'état « Déconnecté » et les graphiques restent vides.

---

## 7. Entraîner et évaluer les modèles

### Protocole complet (93 sujets)

```powershell
python -m src.train --data "C:\Users\USER\Downloads\Dataset_BrainLinkPro (1)\Dataset_BrainLinkPro" --out results
```

Sorties : `results/results_summary.json`, `results/rapport.txt`, figures PNG,
et `models/best_model.joblib`.

### Modèle par modèle (code pédagogique)

```powershell
python -m eeg_models.train_all
python -m eeg_models.random_forest
python -m eeg_models.svm_rbf
python -m eeg_models.cnn1d --epochs 2 --max-subjects 8
```

### Inférence en ligne de commande

```powershell
python -m eeg_models.predict --file "C:\Users\USER\Downloads\Test\Concentration\P01_Concentration.xlsx"
```

Le mode `--max-subjects` ne sauvegarde plus le modèle final : il ne peut donc
plus écraser `models/best_model.joblib`.

---

## 8. Liaison MATLAB → Python → IA → site web

```
Casque BrainLink Pro
        │  Bluetooth Low Energy
        ├──────────────────────────────┐
        ▼                              ▼
MATLAB (main_BrainLinkPro.m…)   src/brainlink.py + src/thinkgear.py
        │  export .xlsx                 │  flux direct (temps réel)
        ▼                              ▼
Python — src/data_loader.py     src/live.py (fenêtre glissante 10 s)
        │  62 caractéristiques par essai
        ├──► eeg_models/*.py  (entraînement + LOSO + métriques)
        │        └──► models/*.joblib
        └──► src/stft_features.py (Log-STFT)
                 │
                 ▼
Flask — webapp/app.py + webapp/analytics.py
        │  API JSON + rendu Jinja2
        ▼
Navigateur — dashboard Plotly (Dark Emerald)
```

- MATLAB reste la source d'acquisition : aucun script MATLAB n'a été modifié.
- Python lit les Excel produits, sans remplacer les données réelles.
- Le site ne réentraîne rien : il charge les `.joblib` et appelle les mêmes
  fonctions d'extraction de caractéristiques que l'entraînement, ce qui garantit
  la cohérence entre les métriques et les prédictions affichées.

---

## 9. Identité visuelle du dashboard

Palette *Dark Emerald* appliquée à toutes les pages, cartes, boutons et graphiques :

| Rôle | Couleur |
|---|---|
| Fond principal | `#080B09` |
| Fond secondaire | `#101713` |
| Vert forêt | `#123D2B` |
| Émeraude | `#087A50` |
| Vert menthe | `#72D6A0` |
| Texte principal | `#E8F0EB` |
| Texte secondaire | `#899B90` |

Caractéristiques : glassmorphism discret, bordures fines, halos verts très
discrets, animations d'entrée, navigation responsive, graphiques Plotly interactifs.
Plotly est servi localement (`webapp/static/vendor/plotly.min.js`) : le site
fonctionne sans connexion Internet.

---

## 10. Fichiers créés / modifiés

### Créés

- `webapp/__init__.py`, `webapp/app.py`, `webapp/analytics.py`
- `webapp/templates/` : `base.html`, `macros.html`, `overview.html`,
  `surveillance.html`, `live.html`, `bands.html`, `cognitive.html`,
  `models.html`, `results.html`, `about.html`, `partials/sidebar.html`
- `webapp/static/css/style.css`
- `webapp/static/js/common.js`, `webapp/static/js/live.js`
- `src/thinkgear.py`, `src/brainlink.py`, `src/live.py`, `src/live_gui.py`
- `webapp/static/vendor/plotly.min.js`
- `eeg_models/` : `common.py`, `__init__.py`, `random_forest.py`,
  `xgboost_model.py`, `svm_rbf.py`, `logistic_regression.py`, `knn.py`,
  `mlp.py`, `svm_mi_top20.py`, `cnn1d.py`, `cnn2d_logstft.py`,
  `train_all.py`, `predict.py`, `README.md`
- `Lancer_Site_BrainLink.bat`
- `models/` : `SVM_RBF.joblib`, `RandomForest.joblib`, `KNN.joblib`,
  `LogisticRegression.joblib`, `MLP.joblib`, `XGBoost.joblib`,
  `SVM_MI_top20.joblib`
- `Dockerfile`, `.dockerignore`, `requirements-deploy.txt`, `render.yaml`
- `deploy/publier_source.py`
- `data/Dataset_BrainLinkPro/` (copie du dataset pour le déploiement)

### Modifiés

- `src/train.py` : enregistre la BA dans le bundle, et empêche le mode rapide
  d'écraser le modèle déployé.
- `src/gui.py` : liste déroulante des modèles avec score BA, bouton « Casque en direct ».
- `webapp/app.py` : routes `/live` et `/api/live/*`.
- `webapp/templates/partials/sidebar.html`, `webapp/templates/macros.html` :
  entrée de navigation et icône Bluetooth.
- `requirements.txt` : ajout de Flask puis de `bleak`.
- `README.md` : cette documentation.

### Préservés

- `src/config.py`, `src/data_loader.py`, `src/preprocess.py`,
  `src/stft_features.py`, `src/classic_models.py`, `src/save_all_models.py`
- `results/` existants et scripts MATLAB du dossier Téléchargements.

---

## 11. Mettre le site en ligne (lien durable)

Le site est en ligne :

```
https://brainlink-pro.onrender.com
```

Il est hébergé gratuitement sur **Render** (service web Docker, sans carte
bancaire, 750 h/mois) et déployé depuis le dépôt GitHub public :

```
https://github.com/israanj472/brainlink-pro
```

Hugging Face Spaces Docker n'est plus gratuit depuis 2026 (abonnement PRO requis)
et Render refuse une URL Hugging Face comme source (« Invalid repository URL ») :
c'est pourquoi la source de déploiement est GitHub.

### Comment le site a été déployé

1. Créer un compte gratuit sur <https://render.com> (e-mail suffisant).
2. Créer un jeton GitHub **classic** avec le seul droit `public_repo`
   (<https://github.com/settings/tokens>).
3. Publier le projet (crée le dépôt public et envoie les 281 fichiers) :
   ```powershell
   set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxx
   python deploy/publier_github.py
   ```
4. Ouvrir le lien Blueprint, saisir le nom demandé puis cliquer sur **Deploy** :
   ```
   https://render.com/deploy?repo=https://github.com/israanj472/brainlink-pro
   ```
   Le fichier `render.yaml` applique automatiquement : Docker, plan Free,
   Frankfurt, health check `/healthz`, variable `BRAINLINK_REMOTE=1`.

Création manuelle équivalente : **New → Web Service → Public Git Repository**,
coller l'URL GitHub, puis Name `brainlink-pro`, Region `Frankfurt`, Branch `main`,
Runtime `Docker`, Plan `Free`, Health Check `/healthz`, variable
`BRAINLINK_REMOTE=1`.

Une fois le site en ligne, **révoquer le jeton GitHub**
(Settings → Developer settings → Personal access tokens → Tokens (classic) →
Delete) et supprimer `deploy/.github_token`.

Le dépôt Hugging Face `najlaoui/brainlink-pro` reste un miroir facultatif des
données et du code, mais il n'est plus la source du déploiement.

### Validation locale de l'image

L'image a été construite et testée sur cette machine avant le déploiement :

- les 10 pages répondent en HTTP 200 (`/`, `/surveillance`, `/live`, `/bandes`,
  `/attention`, `/meditation`, `/modeles`, `/resultats`, `/apropos`, `/healthz`) ;
- les 8 modèles se chargent et prédisent le bon label sur `P01` et `P42`
  (RandomForest 0,690 ; XGBoost 0,681 ; SVM RBF 0,670 ; …) ;
- la mémoire du conteneur reste autour de **174 Mo**, sous la limite de 512 Mo
  du plan gratuit.

### Validation en ligne (depuis Internet)

- `https://brainlink-pro.onrender.com/healthz` répond `ok` ;
- les 10 pages répondent en HTTP 200 ;
- `P01 / Repos calme` → RandomForest (BA 0,690), `P42 / Concentration` →
  XGBoost (BA 0,681) ;
- bandes et spectrogramme Log-STFT se calculent côté serveur ;
- la page « Casque en direct » affiche le bandeau « Bluetooth indisponible en
  ligne » et l'API refuse la connexion BLE avec une explication.

### Particularités du site en ligne

- Le **Bluetooth est désactivé** : le casque ne peut être joint que depuis
  l'ordinateur local. La page « Casque en direct » l'indique explicitement.
- Toutes les autres pages fonctionnent : surveillance EEG, bandes, attention,
  méditation, modèles, résultats, prédiction sur fichier `.xlsx`.
- Le service gratuit de Render s'endort après 15 minutes sans visite et redémarre
  en une minute environ au premier accès.
- Le dépôt public rend le dataset et les modèles téléchargeables. Les participants
  sont anonymisés (`P01`, `P02`, …).
- Les versions sont épinglées dans `requirements-deploy.txt` : les modèles
  `.joblib` ont été enregistrés avec **scikit-learn 1.9.1**, et une version plus
  récente casse le rechargement des forêts aléatoires. Le site signale
  explicitement tout modèle illisible au lieu de le remplacer silencieusement.

Fichiers concernés : `Dockerfile`, `.dockerignore`, `requirements-deploy.txt`,
`render.yaml`, `deploy/publier_github.py`, `deploy/connexion_github.py`,
`deploy/deploy_render.py`.

---

## 12. Limites et honnêteté scientifique

- La meilleure balanced accuracy (0,690) reste modérée : la classification
  inter-sujets de deux états mentaux avec un casque grand public est difficile.
- Les scores Attention/Méditation sont fournis par le firmware du casque, pas
  des mesures cliniques.
- Le dashboard n'est pas un dispositif médical.
- Les CNN n'ont pas été entraînés ; leurs performances ne sont donc pas affichées.
- En temps réel, le casque fournit environ un paquet de bandes par seconde :
  la fenêtre de 10 s contient donc moins de points qu'un essai exporté par
  MATLAB. La prédiction live est une démonstration cohérente, pas une mesure
  clinique.
- Le BrainLink Pro n'accepte qu'un seul client Bluetooth : MATLAB, l'application
  NeuroSky et cette application ne peuvent pas être connectés simultanément.
