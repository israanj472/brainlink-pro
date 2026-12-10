
"""Modèles classiques (features tabulaires) + évaluation LOSO."""
from __future__ import annotations
import time
from typing import Dict, List, Tuple
import numpy as np

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from .preprocess import make_loso_splits, compute_metrics

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def get_models(random_state: int = 42) -> Dict[str, object]:
    models = {
        "SVM_RBF": SVC(kernel="rbf", C=2.0, gamma="scale", random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2,
                                               random_state=random_state, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "LogisticRegression": LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=random_state),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                             alpha=1e-3, learning_rate_init=1e-3, max_iter=800, random_state=random_state),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0, random_state=random_state,
            eval_metric="logloss", n_jobs=-1, verbosity=0
        )
    return models


def evaluate_model_loso(model, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        scale: bool = True) -> Dict:
    """Évalue un modèle avec validation Leave-One-Subject-Out."""
    y_true_all = []
    y_pred_all = []
    fold_metrics = []
    subjects = []
    t0 = time.time()
    for train_idx, test_idx, subj in make_loso_splits(groups):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]

        if scale:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(Xtr)
            Xte = scaler.transform(Xte)

        # clone-like fresh model
        from sklearn.base import clone
        mdl = clone(model)
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xte)
        y_true_all.extend(yte.tolist())
        y_pred_all.extend(pred.tolist())
        m = compute_metrics(yte, pred)
        m["subject"] = str(subj)
        m["n_test"] = int(len(yte))
        fold_metrics.append(m)
        subjects.append(str(subj))

    elapsed = time.time() - t0
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    global_metrics = compute_metrics(y_true_all, y_pred_all) if len(y_true_all) else {}
    # mean over subjects
    subj_bacc = [m["balanced_accuracy"] for m in fold_metrics]
    result = {
        "global": global_metrics,
        "folds": fold_metrics,
        "n_subjects": len(fold_metrics),
        "mean_subject_balanced_accuracy": float(np.mean(subj_bacc)) if subj_bacc else 0.0,
        "std_subject_balanced_accuracy": float(np.std(subj_bacc)) if subj_bacc else 0.0,
        "time_seconds": float(elapsed),
        "y_true": y_true_all,
        "y_pred": y_pred_all,
    }
    return result


def evaluate_feature_selection_loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                                    k: int = 20, random_state: int = 42) -> Dict:
    """E2/E3 style: sélection de features (mutual info) dans la boucle LOSO (pas de fuite)."""
    base = SVC(kernel="rbf", C=2.0, gamma="scale", random_state=random_state)
    y_true_all, y_pred_all, fold_metrics = [], [], []
    t0 = time.time()
    for train_idx, test_idx, subj in make_loso_splits(groups):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)
        kk = min(k, Xtr.shape[1])
        selector = SelectKBest(mutual_info_classif, k=kk)
        Xtr = selector.fit_transform(Xtr, ytr)
        Xte = selector.transform(Xte)
        from sklearn.base import clone
        mdl = clone(base)
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xte)
        y_true_all.extend(yte.tolist()); y_pred_all.extend(pred.tolist())
        m = compute_metrics(yte, pred); m["subject"] = str(subj); fold_metrics.append(m)
    elapsed = time.time() - t0
    y_true_all = np.array(y_true_all); y_pred_all = np.array(y_pred_all)
    global_metrics = compute_metrics(y_true_all, y_pred_all) if len(y_true_all) else {}
    subj_bacc = [m["balanced_accuracy"] for m in fold_metrics]
    return {
        "global": global_metrics, "folds": fold_metrics, "n_subjects": len(fold_metrics),
        "mean_subject_balanced_accuracy": float(np.mean(subj_bacc)) if subj_bacc else 0.0,
        "std_subject_balanced_accuracy": float(np.std(subj_bacc)) if subj_bacc else 0.0,
        "time_seconds": float(elapsed), "y_true": y_true_all, "y_pred": y_pred_all,
        "k": k,
    }


def run_all_classic_models(X: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int = 42) -> Dict[str, Dict]:
    models = get_models(random_state=random_state)
    results = {}
    for name, model in models.items():
        print(f"  [LOSO] {name} ...")
        res = evaluate_model_loso(model, X, y, groups, scale=True)
        results[name] = res
        g = res["global"]
        print(f"    -> BA={g.get('balanced_accuracy',0):.3f} Acc={g.get('accuracy',0):.3f} F1={g.get('f1_macro',0):.3f} ( {res['time_seconds']:.1f}s )")
    return results
