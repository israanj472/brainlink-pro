
"""Chargement des données BrainLink Pro (fichiers Excel)."""
from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

from .config import CLASSES, LABEL_MAP, BANDES, FS_RAW


def _read_sheet(xlsx_path: Path, sheet: str) -> pd.DataFrame:
    return pd.read_excel(xlsx_path, sheet_name=sheet, engine="openpyxl")


def participant_id_from_name(name: str) -> str:
    m = re.search(r"(P\d+)", name, re.IGNORECASE)
    return m.group(1).upper() if m else Path(name).stem


def list_participant_files(dataset_dir: Path) -> Dict[str, Dict[str, Path]]:
    """Retourne {participant_id: {classe: path_xlsx}}."""
    participants: Dict[str, Dict[str, Path]] = {}
    for cls in CLASSES:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            # some datasets nest the folder
            for cand in dataset_dir.rglob(cls):
                if cand.is_dir():
                    cls_dir = cand
                    break
        if not cls_dir.exists():
            continue
        for f in sorted(cls_dir.glob("*.xlsx")):
            pid = participant_id_from_name(f.name)
            participants.setdefault(pid, {})[cls] = f
    # keep only participants having both classes
    return {pid: v for pid, v in participants.items() if all(c in v for c in CLASSES)}


def load_power_features(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Charge les caractéristiques de puissance des bandes (Puissance_Bandes).

    Retourne:
        X: (n_samples, n_features)  - une ligne par (participant, classe, essai)
        y: (n_samples,)
        groups: (n_samples,) identifiant participant (pour LOSO)
        feature_names: liste des noms de features
    """
    participants = list_participant_files(dataset_dir)
    rows = []
    labels = []
    groups = []
    pids = []
    # features: mean/std/min/max per band + band ratios + attention/meditation stats
    feature_names = None

    for pid, cls_files in sorted(participants.items()):
        for cls, path in cls_files.items():
            try:
                tp = _read_sheet(path, "Puissance_Bandes")
                ti = _read_sheet(path, "Indicateurs")
            except Exception:
                continue
            if tp is None or tp.empty:
                continue
            # ensure numeric bands
            bands_present = [b for b in BANDES if b in tp.columns]
            if not bands_present:
                continue
            for essai, g in tp.groupby("Essai"):
                g = g.copy()
                for b in bands_present:
                    g[b] = pd.to_numeric(g[b], errors="coerce")
                mat = g[bands_present].to_numpy(dtype=float)
                # drop rows all-nan
                valid = np.isfinite(mat).any(axis=1)
                mat = mat[valid]
                if mat.size == 0:
                    continue
                feat = {}
                for i, b in enumerate(bands_present):
                    v = mat[:, i]
                    v = v[np.isfinite(v)]
                    if v.size == 0:
                        v = np.array([0.0])
                    feat[f"{b}_mean"] = float(np.mean(v))
                    feat[f"{b}_std"] = float(np.std(v))
                    feat[f"{b}_min"] = float(np.min(v))
                    feat[f"{b}_max"] = float(np.max(v))
                    feat[f"{b}_energy"] = float(np.sum(v * v) / max(len(v), 1))
                # relative powers
                total = np.sum([feat.get(f"{b}_mean", 0.0) for b in bands_present]) + 1e-12
                for b in bands_present:
                    feat[f"{b}_rel"] = feat.get(f"{b}_mean", 0.0) / total
                # ratios useful for attention/relaxation
                alpha = feat.get("LowAlpha_mean", 0.0) + feat.get("HighAlpha_mean", 0.0)
                beta = feat.get("LowBeta_mean", 0.0) + feat.get("HighBeta_mean", 0.0)
                theta = feat.get("Theta_mean", 0.0)
                delta = feat.get("Delta_mean", 0.0)
                gamma = feat.get("LowGamma_mean", 0.0) + feat.get("MidGamma_mean", 0.0)
                feat["beta_alpha_ratio"] = beta / (alpha + 1e-9)
                feat["theta_beta_ratio"] = theta / (beta + 1e-9)
                feat["alpha_theta_ratio"] = alpha / (theta + 1e-9)
                feat["delta_alpha_ratio"] = delta / (alpha + 1e-9)
                feat["gamma_beta_ratio"] = gamma / (beta + 1e-9)
                feat["engagement_index"] = beta / (alpha + theta + 1e-9)

                # attention / meditation indicators
                if ti is not None and not ti.empty and "Indicateur" in ti.columns:
                    ti_e = ti[ti["Essai"] == essai]
                    for ind in ["Attention", "Meditation"]:
                        vals = pd.to_numeric(ti_e.loc[ti_e["Indicateur"] == ind, "Valeur"], errors="coerce").dropna().to_numpy(dtype=float)
                        if vals.size == 0:
                            vals = np.array([0.0])
                        feat[f"{ind}_mean"] = float(np.mean(vals))
                        feat[f"{ind}_std"] = float(np.std(vals))
                        feat[f"{ind}_min"] = float(np.min(vals))
                        feat[f"{ind}_max"] = float(np.max(vals))

                if feature_names is None:
                    feature_names = list(feat.keys())
                # align
                row = [feat.get(k, 0.0) for k in feature_names]
                rows.append(row)
                labels.append(LABEL_MAP[cls])
                groups.append(pid)
                pids.append(pid)

    X = np.array(rows, dtype=float)
    y = np.array(labels, dtype=int)
    groups = np.array(groups)
    if feature_names is None:
        feature_names = []
    # replace nan/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, groups, feature_names


def load_raw_trials(dataset_dir: Path, max_len: Optional[int] = None) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Charge les signaux EEG bruts par essai.

    Retourne:
        signals: liste de np.ndarray (1D) (un par essai)
        y: labels
        groups: participant ids
    """
    participants = list_participant_files(dataset_dir)
    signals = []
    labels = []
    groups = []
    for pid, cls_files in sorted(participants.items()):
        for cls, path in cls_files.items():
            try:
                tr = _read_sheet(path, "EEG_Brut")
            except Exception:
                continue
            if tr is None or tr.empty or "EEG_Brut" not in tr.columns:
                continue
            for essai, g in tr.groupby("Essai"):
                sig = pd.to_numeric(g["EEG_Brut"], errors="coerce").dropna().to_numpy(dtype=float)
                if sig.size < 64:
                    continue
                signals.append(sig)
                labels.append(LABEL_MAP[cls])
                groups.append(pid)
    return signals, np.array(labels, dtype=int), np.array(groups)


def load_single_xlsx(path: Path) -> Dict:
    """Charge un fichier xlsx et retourne ses composantes (pour prédiction GUI)."""
    out = {"path": str(path)}
    try:
        out["raw"] = _read_sheet(path, "EEG_Brut")
    except Exception:
        out["raw"] = pd.DataFrame()
    try:
        out["power"] = _read_sheet(path, "Puissance_Bandes")
    except Exception:
        out["power"] = pd.DataFrame()
    try:
        out["ind"] = _read_sheet(path, "Indicateurs")
    except Exception:
        out["ind"] = pd.DataFrame()
    try:
        out["meta"] = _read_sheet(path, "Metadonnees")
    except Exception:
        out["meta"] = pd.DataFrame()
    return out


def extract_features_from_record(record: Dict, feature_names: List[str]) -> np.ndarray:
    """Extrait le vecteur de features d'un enregistrement (même logique que load_power_features)."""
    tp = record.get("power", pd.DataFrame())
    ti = record.get("ind", pd.DataFrame())
    rows = []
    if tp is None or tp.empty:
        return np.zeros((1, len(feature_names)), dtype=float)
    bands_present = [b for b in BANDES if b in tp.columns]
    for essai, g in tp.groupby("Essai") if "Essai" in tp.columns else [(1, tp)]:
        g = g.copy()
        for b in bands_present:
            g[b] = pd.to_numeric(g[b], errors="coerce")
        mat = g[bands_present].to_numpy(dtype=float)
        valid = np.isfinite(mat).any(axis=1)
        mat = mat[valid]
        if mat.size == 0:
            continue
        feat = {}
        for i, b in enumerate(bands_present):
            v = mat[:, i]
            v = v[np.isfinite(v)]
            if v.size == 0:
                v = np.array([0.0])
            feat[f"{b}_mean"] = float(np.mean(v))
            feat[f"{b}_std"] = float(np.std(v))
            feat[f"{b}_min"] = float(np.min(v))
            feat[f"{b}_max"] = float(np.max(v))
            feat[f"{b}_energy"] = float(np.sum(v * v) / max(len(v), 1))
        total = np.sum([feat.get(f"{b}_mean", 0.0) for b in bands_present]) + 1e-12
        for b in bands_present:
            feat[f"{b}_rel"] = feat.get(f"{b}_mean", 0.0) / total
        alpha = feat.get("LowAlpha_mean", 0.0) + feat.get("HighAlpha_mean", 0.0)
        beta = feat.get("LowBeta_mean", 0.0) + feat.get("HighBeta_mean", 0.0)
        theta = feat.get("Theta_mean", 0.0)
        delta = feat.get("Delta_mean", 0.0)
        gamma = feat.get("LowGamma_mean", 0.0) + feat.get("MidGamma_mean", 0.0)
        feat["beta_alpha_ratio"] = beta / (alpha + 1e-9)
        feat["theta_beta_ratio"] = theta / (beta + 1e-9)
        feat["alpha_theta_ratio"] = alpha / (theta + 1e-9)
        feat["delta_alpha_ratio"] = delta / (alpha + 1e-9)
        feat["gamma_beta_ratio"] = gamma / (beta + 1e-9)
        feat["engagement_index"] = beta / (alpha + theta + 1e-9)
        if ti is not None and not ti.empty and "Indicateur" in ti.columns:
            ti_e = ti[ti["Essai"] == essai] if "Essai" in ti.columns else ti
            for ind in ["Attention", "Meditation"]:
                vals = pd.to_numeric(ti_e.loc[ti_e["Indicateur"] == ind, "Valeur"], errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size == 0:
                    vals = np.array([0.0])
                feat[f"{ind}_mean"] = float(np.mean(vals))
                feat[f"{ind}_std"] = float(np.std(vals))
                feat[f"{ind}_min"] = float(np.min(vals))
                feat[f"{ind}_max"] = float(np.max(vals))
        rows.append([feat.get(k, 0.0) for k in feature_names])
    if not rows:
        return np.zeros((1, len(feature_names)), dtype=float)
    X = np.array(rows, dtype=float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
