"""
webapp.analytics
================
Accès aux données EEG réelles du projet BrainLink Pro.

Toutes les valeurs affichées par le tableau de bord proviennent :
  - des fichiers Excel du dataset (EEG_Brut, Puissance_Bandes, Indicateurs, Metadonnees) ;
  - des résultats d'évaluation réellement produits (results/results_summary.json) ;
  - des modèles réellement entraînés (models/*.joblib).

Aucune donnée n'est inventée. Les fichiers sont lus à la demande puis mis en cache.
"""
from __future__ import annotations

import json
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_DIR, TEST_DIR, FS_RAW, BANDES, LABEL_MAP  # noqa: E402
from src.data_loader import (  # noqa: E402
    list_participant_files,
    load_single_xlsx,
    extract_features_from_record,
)
from src.stft_features import compute_log_stft  # noqa: E402
from src.classic_models import get_models  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "results" / "results_summary.json"
MODELS_DIR = PROJECT_ROOT / "models"
WEB_DATA = Path(__file__).resolve().parent / "data"

NB_TRIALS = 3
MAX_SIGNAL_POINTS = 1400

_lock = threading.Lock()

# ----------------------------------------------------------------------------
# Infos modèles
# ----------------------------------------------------------------------------

MODEL_CATALOG = {
    "RandomForest": {
        "label": "Random Forest",
        "family": "Forêt aléatoire",
        "algorithm": "Ensemble de 300 arbres de décision (bagging + sous-espaces aléatoires)",
        "hyperparams": "n_estimators=300 · min_samples_leaf=2 · max_features=√p",
        "objective": "Frontière non linéaire robuste, peu sensible à l'échelle des variables",
        "input": "Vecteur de 62 caractéristiques (bandes + ratios + Attention/Méditation)",
        "output": "Classe binaire {Repos calme, Concentration} + probabilités",
        "code": "eeg_models/random_forest.py",
        "trained": True,
    },
    "XGBoost": {
        "label": "XGBoost",
        "family": "Gradient boosting",
        "algorithm": "Boosting de 300 arbres peu profonds avec régularisation L2",
        "hyperparams": "n_estimators=300 · max_depth=4 · lr=0.05 · subsample=0.9",
        "objective": "Modèle séquentiel qui corrige les erreurs des arbres précédents",
        "input": "Vecteur de 62 caractéristiques",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/xgboost_model.py",
        "trained": True,
    },
    "SVM_RBF": {
        "label": "SVM (noyau RBF)",
        "family": "Machine à vecteurs de support",
        "algorithm": "Hyperplan à marge maximale dans un espace de noyau gaussien",
        "hyperparams": "kernel=rbf · C=2.0 · gamma=scale",
        "objective": "Séparation non linéaire des deux états avec marge maximale",
        "input": "Vecteur de 62 caractéristiques normalisées",
        "output": "Classe binaire (decision_function)",
        "code": "eeg_models/svm_rbf.py",
        "trained": True,
    },
    "LogisticRegression": {
        "label": "Régression logistique",
        "family": "Modèle linéaire",
        "algorithm": "Régression logistique binaire (descente de gradient L-BFGS)",
        "hyperparams": "C=1.0 · solver=lbfgs · max_iter=2000",
        "objective": "Référence linéaire interprétable",
        "input": "Vecteur de 62 caractéristiques normalisées",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/logistic_regression.py",
        "trained": True,
    },
    "KNN": {
        "label": "K plus proches voisins",
        "family": "Instance-based",
        "algorithm": "Vote pondéré des 7 voisins les plus proches (distance euclidienne)",
        "hyperparams": "n_neighbors=7 · weights=distance",
        "objective": "Référence non paramétrique",
        "input": "Vecteur de 62 caractéristiques normalisées",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/knn.py",
        "trained": True,
    },
    "MLP": {
        "label": "Réseau MLP",
        "family": "Réseau de neurones",
        "algorithm": "Perceptron multicouche 62 → 64 → 32 → 2",
        "hyperparams": "hidden=(64,32) · relu · adam · alpha=1e-3 · max_iter=800",
        "objective": "Frontière non linéaire apprise par rétropropagation",
        "input": "Vecteur de 62 caractéristiques normalisées",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/mlp.py",
        "trained": True,
    },
    "SVM_MI_top20": {
        "label": "SVM + sélection MI (top 20)",
        "family": "SVM + sélection de variables",
        "algorithm": "SelectKBest(mutual_info_classif, k=20) puis SVM RBF",
        "hyperparams": "k=20 · C=2.0 · gamma=scale",
        "objective": "Réduire les variables peu informatives (expérience E3)",
        "input": "62 caractéristiques → 20 sélectionnées",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/svm_mi_top20.py",
        "trained": True,
    },
    "CNN1D": {
        "label": "CNN 1D (signal brut)",
        "family": "Deep learning",
        "algorithm": "4 blocs Conv1d→BatchNorm→ReLU→MaxPool + pooling global + FC(64→2)",
        "hyperparams": "noyaux 31/15/7 · 16/32/64 filtres · dropout 0.5",
        "objective": "Apprendre la structure temporelle directement sur EEG brut (E6)",
        "input": "Signal brut normalisé, forme (1, 7872) — 512 Hz × ~15,4 s",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/cnn1d.py",
        "trained": False,
        "note": "Code implémenté (notebook + portage .py), non réentraîné localement.",
    },
    "CNN2D": {
        "label": "CNN 2D (Log-STFT)",
        "family": "Deep learning",
        "algorithm": "3 blocs Conv2d→BatchNorm→ReLU→MaxPool + pooling global + FC(64→2)",
        "hyperparams": "filtres 16/32/64 · noyau 3×3 · dropout 0.5",
        "objective": "Exploiter les motifs temps-fréquence des spectrogrammes Log-STFT (E7)",
        "input": "Spectrogramme Log-STFT (1, F, T)",
        "output": "Classe binaire + probabilités",
        "code": "eeg_models/cnn2d_logstft.py",
        "trained": False,
        "note": "Code implémenté (notebook + portage .py), non réentraîné localement.",
    },
}


# ----------------------------------------------------------------------------
# Index des participants et cache
# ----------------------------------------------------------------------------

@lru_cache(maxsize=1)
def participants_index() -> Dict[str, Dict[str, str]]:
    """{participant: {classe: chemin_xlsx}} — scanné une seule fois."""
    raw = list_participant_files(DATASET_DIR)
    return {
        pid: {cls: str(path) for cls, path in files.items()}
        for pid, files in raw.items()
    }


def participants() -> List[str]:
    return sorted(participants_index().keys())


@lru_cache(maxsize=16)
def _load(pid: str, cls: str) -> dict:
    path = participants_index()[pid][cls]
    return load_single_xlsx(Path(path))


def dataset_info() -> Dict:
    idx = participants_index()
    return {
        "n_participants": len(idx),
        "n_files": sum(len(v) for v in idx.values()),
        "n_trials": len(idx) * 2 * NB_TRIALS,
        "fs": FS_RAW,
        "n_bands": len(BANDES),
        "classes": ["Repos_calme", "Concentration"],
        "dataset_dir": str(DATASET_DIR),
    }


# ----------------------------------------------------------------------------
# Statistiques globales (précalculées depuis le vrai jeu de données)
# ----------------------------------------------------------------------------

def _compute_global_stats_from_csv() -> Optional[Dict]:
    """Calcule les moyennes par classe à partir de features_dataset.csv (données réelles)."""
    import csv
    csv_path = Path(r"C:\Users\USER\Downloads\features_dataset.csv")
    if not csv_path.exists():
        return None
    try:
        with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception:
        return None
    if not rows:
        return None

    def fnum(v):
        try:
            return float(v)
        except Exception:
            return None

    classes = {"0": "Repos_calme", "1": "Concentration"}
    acc = {c: {"bands": {b: [] for b in BANDES}, "att": [], "med": []} for c in classes.values()}
    per_participant = {}
    for r in rows:
        lab = str(r.get("label", "")).strip()
        cls = classes.get(lab)
        if cls is None:
            continue
        for b in BANDES:
            v = fnum(r.get(f"{b}_mean"))
            if v is not None:
                acc[cls]["bands"][b].append(v)
        a = fnum(r.get("att_mean"))
        m = fnum(r.get("med_mean"))
        if a is not None:
            acc[cls]["att"].append(a)
        if m is not None:
            acc[cls]["med"].append(m)
        pid = str(r.get("participant", "")).strip()
        if pid:
            slot = per_participant.setdefault(pid, {c: {"att": [], "med": []} for c in classes.values()})
            if a is not None:
                slot[cls]["att"].append(a)
            if m is not None:
                slot[cls]["med"].append(m)

    stats = {"source": "features_dataset.csv", "classes": {}, "participants": {}}
    for cls, data in acc.items():
        stats["classes"][cls] = {
            "bands": {b: (float(np.mean(v)) if v else None) for b, v in data["bands"].items()},
            "attention": float(np.mean(data["att"])) if data["att"] else None,
            "meditation": float(np.mean(data["med"])) if data["med"] else None,
            "n_trials": max((len(v) for v in data["bands"].values()), default=0),
        }
    for pid, slot in per_participant.items():
        stats["participants"][pid] = {
            cls: {
                "attention": float(np.mean(v["att"])) if v["att"] else None,
                "meditation": float(np.mean(v["med"])) if v["med"] else None,
            }
            for cls, v in slot.items()
        }
    return stats


def global_stats() -> Dict:
    """Charge (ou calcule puis sauvegarde) les statistiques globales."""
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    cache = WEB_DATA / "global_stats.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    stats = _compute_global_stats_from_csv()
    if stats is None:
        stats = {"source": "indisponible", "classes": {}, "participants": {}}
    cache.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


# ----------------------------------------------------------------------------
# Résultats & modèles réellement entraînés
# ----------------------------------------------------------------------------

def results_summary() -> Dict:
    if not RESULTS_PATH.exists():
        return {}
    try:
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def models_payload() -> List[Dict]:
    summary = results_summary()
    out = []
    for key, meta in MODEL_CATALOG.items():
        s = summary.get(key, {})
        joblib_file = MODELS_DIR / ("best_model.joblib" if key == "best_model" else f"{key}.joblib")
        item = dict(meta)
        item["key"] = key
        item["metrics"] = {
            k: s.get(k)
            for k in [
                "balanced_accuracy", "accuracy", "precision_macro", "recall_macro",
                "sensitivity", "specificity", "f1_macro", "mcc",
                "mean_subject_balanced_accuracy", "std_subject_balanced_accuracy",
                "time_seconds", "n_subjects",
            ]
            if s.get(k) is not None
        }
        cm = s.get("confusion_matrix")
        item["confusion"] = cm
        item["model_file"] = joblib_file.name if joblib_file.exists() else None
        item["model_file_exists"] = joblib_file.exists()
        if key in ("CNN1D", "CNN2D"):
            item["trained"] = False
            item["model_file_exists"] = False
        out.append(item)
    # trier les modèles entraînés par BA décroissante, CNN à la fin
    out.sort(key=lambda m: (
        0 if m["trained"] else 1,
        -(m["metrics"].get("balanced_accuracy") or 0),
    ))
    return out


def best_model_name() -> Optional[str]:
    summary = results_summary()
    name = summary.get("best_model")
    if name:
        return name
    scored = [
        (k, v.get("balanced_accuracy", 0))
        for k, v in summary.items()
        if isinstance(v, dict) and "balanced_accuracy" in v
    ]
    return max(scored, key=lambda x: x[1])[0] if scored else None


# ----------------------------------------------------------------------------
# Signaux, bandes, indicateurs (par participant / classe / essai)
# ----------------------------------------------------------------------------

def _trial_df(df, essai: int):
    import pandas as pd
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame()
    if "Essai" in df.columns:
        try:
            return df[df["Essai"] == essai]
        except Exception:
            return df
    return df


def signal_payload(pid: str, cls: str, essai: int) -> Dict:
    rec = _load(pid, cls)
    raw = rec.get("raw")
    df = _trial_df(raw, essai)
    if df is None or df.empty or "EEG_Brut" not in df.columns:
        return {"ok": False, "error": "Signal EEG brut indisponible"}

    import pandas as pd

    s = pd.to_numeric(df["EEG_Brut"], errors="coerce").dropna().to_numpy(dtype=float)
    if s.size == 0:
        return {"ok": False, "error": "Signal vide"}

    if "Temps_s" in df.columns:
        t = df["Temps_s"].to_numpy(dtype=float)
        t = t[: len(s)]
    else:
        t = np.arange(len(s)) / FS_RAW

    step = max(1, math.ceil(len(s) / MAX_SIGNAL_POINTS))
    s_ds = s[::step]
    t_ds = t[::step]

    meta = rec.get("meta")
    duration = None
    if meta is not None and not meta.empty and "Duree_s" in meta.columns:
        duration = float(meta.iloc[0]["Duree_s"])

    return {
        "ok": True,
        "participant": pid,
        "classe": cls,
        "essai": essai,
        "fs": FS_RAW,
        "duration": duration,
        "n_samples": int(len(s)),
        "stats": {
            "mean": float(np.mean(s)),
            "std": float(np.std(s)),
            "min": float(np.min(s)),
            "max": float(np.max(s)),
            "rms": float(np.sqrt(np.mean(s ** 2))),
        },
        "time": [round(float(x), 4) for x in t_ds],
        "signal": [float(x) for x in s_ds],
    }


def spectrogram_payload(pid: str, cls: str, essai: int) -> Dict:
    rec = _load(pid, cls)
    raw = rec.get("raw")
    df = _trial_df(raw, essai)
    if df is None or df.empty or "EEG_Brut" not in df.columns:
        return {"ok": False, "error": "Signal indisponible"}
    s = df["EEG_Brut"].dropna().to_numpy(dtype=float)
    if s.size < 64:
        return {"ok": False, "error": "Signal trop court"}
    S, freqs, times = compute_log_stft(s, fs=FS_RAW)
    # sous-échantillonnage pour l'affichage
    ft = max(1, math.ceil(len(freqs) / 48))
    tt = max(1, math.ceil(len(times) / 160))
    S = S[::ft, ::tt]
    return {
        "ok": True,
        "freqs": [round(float(x), 2) for x in freqs[::ft]],
        "times": [round(float(x), 3) for x in times[::tt]],
        "z": [[round(float(v), 4) for v in row] for row in S],
        "nperseg": 256,
        "noverlap": 128,
    }


def bands_payload(pid: str, cls: str) -> Dict:
    rec = _load(pid, cls)
    pw = rec.get("power")
    if pw is None or pw.empty:
        return {"ok": False, "error": "Puissance_Bandes indisponible"}
    bands = [b for b in BANDES if b in pw.columns]
    out = {"ok": True, "bands": bands, "trials": []}
    for essai in sorted(pw["Essai"].dropna().unique().tolist()):
        g = pw[pw["Essai"] == essai]
        means = []
        for b in bands:
            v = g[b].dropna().to_numpy(dtype=float)
            means.append(float(np.mean(v)) if v.size else 0.0)
        total = sum(means) or 1.0
        out["trials"].append({
            "essai": int(essai),
            "mean": means,
            "relative": [round(100 * m / total, 2) for m in means],
        })
    return out


def bands_timeline_payload(pid: str, cls: str, essai: int) -> Dict:
    rec = _load(pid, cls)
    pw = rec.get("power")
    if pw is None or pw.empty:
        return {"ok": False, "error": "Puissance_Bandes indisponible"}
    bands = [b for b in BANDES if b in pw.columns]
    g = pw[pw["Essai"] == essai]
    if g.empty:
        return {"ok": False, "error": "Essai vide"}
    z = []
    for const in bands:
        z.append([float(v) for v in g[const].fillna(0).to_numpy()])
    return {"ok": True, "bands": bands, "z": z, "n": int(len(g))}


def indicators_payload(pid: str, cls: str) -> Dict:
    rec = _load(pid, cls)
    ind = rec.get("ind")
    if ind is None or ind.empty or "Indicateur" not in ind.columns:
        return {"ok": False, "error": "Indicateurs indisponibles"}
    out = {"ok": True, "attention": [], "meditation": []}
    for name, key in [("Attention", "attention"), ("Meditation", "meditation")]:
        sub = ind[ind["Indicateur"].astype(str).str.lower() == name.lower()]
        if sub.empty:
            continue
        vals = sub["Valeur"].dropna().to_numpy(dtype=float)
        essais = sub["Essai"].dropna().to_numpy() if "Essai" in sub.columns else np.ones(len(sub))
        out[key] = [
            {"v": float(v), "essai": int(e) if float(e).is_integer() else None}
            for v, e in zip(vals, essais)
        ]
    out["attention_mean"] = float(np.mean([x["v"] for x in out["attention"]])) if out["attention"] else None
    out["meditation_mean"] = float(np.mean([x["v"] for x in out["meditation"]])) if out["meditation"] else None
    out["attention_max"] = max((x["v"] for x in out["attention"]), default=None)
    out["meditation_max"] = max((x["v"] for x in out["meditation"]), default=None)
    return out


# ----------------------------------------------------------------------------
# Prédiction (modèles réellement entraînés)
# ----------------------------------------------------------------------------

_MODEL_LOAD_ERRORS: Dict[str, str] = {}


@lru_cache(maxsize=1)
def _model_bundles() -> Dict[str, dict]:
    import joblib
    bundles = {}
    _MODEL_LOAD_ERRORS.clear()
    for p in MODELS_DIR.glob("*.joblib"):
        try:
            bundles[p.stem] = joblib.load(p)
        except Exception as exc:  # version de scikit-learn incompatible, etc.
            _MODEL_LOAD_ERRORS[p.stem] = f"{type(exc).__name__}: {exc}"
    if _MODEL_LOAD_ERRORS:
        print(f"[analytics] Modèles illisibles : {_MODEL_LOAD_ERRORS}", file=sys.stderr)
    return bundles


def available_models() -> List[Dict]:
    out = []
    for name, b in _model_bundles().items():
        out.append({
            "file": name,
            "name": b.get("model_name", name),
            "balanced_accuracy": b.get("loso_balanced_accuracy"),
        })
    out.sort(key=lambda x: (-(x["balanced_accuracy"] or 0), x["file"]))
    return out


def predict(record: dict, model_file: str = "best_model") -> Dict:
    bundles = _model_bundles()
    requested = model_file
    if model_file not in bundles:
        if model_file in _MODEL_LOAD_ERRORS:
            return {
                "ok": False,
                "error": (
                    f"Le modèle « {model_file} » n'a pas pu être chargé "
                    f"({_MODEL_LOAD_ERRORS[model_file]})."
                ),
                "requested_model": requested,
            }
        # Repli explicite : meilleur modèle réellement chargeable.
        if "best_model" in bundles:
            model_file = "best_model"
        elif bundles:
            model_file = max(
                bundles,
                key=lambda k: bundles[k].get("loso_balanced_accuracy") or 0.0,
            )
        else:
            return {"ok": False, "error": "Aucun modèle .joblib disponible"}
    bundle = bundles[model_file]
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    label_names = bundle.get("label_names", {0: "Repos calme", 1: "Concentration"})

    X = extract_features_from_record(record, feature_names)
    if X.shape[0] == 0:
        return {"ok": False, "error": "Aucune caractéristique extraite"}

    preds = model.predict(X).astype(int)
    classes_attr = getattr(model, "classes_", None)
    if classes_attr is None and hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf") or model.named_steps.get("classifier")
        classes_attr = getattr(clf, "classes_", None) if clf is not None else None
    classes = list(classes_attr) if classes_attr is not None else [0, 1]

    probas = None
    if hasattr(model, "predict_proba"):
        try:
            probas = model.predict_proba(X)
        except Exception:
            probas = None

    votes = {0: 0, 1: 0}
    for p in preds:
        votes[int(p)] = votes.get(int(p), 0) + 1
    majority = max(votes, key=votes.get)

    trial_details = []
    for i, p in enumerate(preds):
        item = {"essai": i + 1, "pred": int(p), "label": label_names.get(int(p), str(p))}
        if probas is not None:
            try:
                item["proba"] = float(probas[i][classes.index(int(p))])
            except Exception:
                item["proba"] = None
        trial_details.append(item)

    proba_mean = None
    if probas is not None:
        mean_p = np.mean(probas, axis=0)
        proba_mean = {
            str(c): float(mean_p[classes.index(c)])
            for c in classes
            if c in [0, 1] and classes.index(c) < len(mean_p)
        }

    result = {
        "ok": True,
        "model_file": model_file,
        "model_name": bundle.get("model_name", model_file),
        "model_ba": bundle.get("loso_balanced_accuracy"),
        "prediction": int(majority),
        "label": label_names.get(int(majority), str(majority)),
        "votes": votes,
        "proba_mean": proba_mean,
        "trials": trial_details,
        "n_trials": int(len(preds)),
    }
    if requested != model_file:
        result["requested_model"] = requested
        result["fallback"] = True
    return result


def predict_path(path: Path, model_file: str = "best_model") -> Dict:
    record = load_single_xlsx(Path(path))
    res = predict(record, model_file)
    res["file"] = Path(path).name
    return res
