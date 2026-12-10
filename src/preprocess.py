
"""Prétraitement et utilitaires d'évaluation (LOSO)."""
from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    confusion_matrix, matthews_corrcoef
)


def make_loso_splits(groups: np.ndarray):
    """Génère des splits Leave-One-Subject-Out.

    Yields (train_idx, test_idx, test_subject).
    """
    subjects = np.array(sorted(np.unique(groups)))
    for subj in subjects:
        test_idx = np.where(groups == subj)[0]
        train_idx = np.where(groups != subj)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield train_idx, test_idx, subj


def scale_train_test(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    return Xtr, Xte, scaler


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    # specificity = recall of class 0 (Repos)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 0 else 0.0
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1_macro": float(f1),
        "mcc": float(mcc),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def aggregate_fold_metrics(fold_metrics: List[Dict]) -> Dict[str, float]:
    if not fold_metrics:
        return {}
    keys = ["accuracy","balanced_accuracy","precision_macro","recall_macro","sensitivity","specificity","f1_macro","mcc"]
    out = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics if k in m]
        out[k + "_mean"] = float(np.mean(vals)) if vals else 0.0
        out[k + "_std"] = float(np.std(vals)) if vals else 0.0
    # global confusion counts
    for k in ["tn","fp","fn","tp"]:
        out[k] = int(np.sum([m.get(k,0) for m in fold_metrics]))
    return out
