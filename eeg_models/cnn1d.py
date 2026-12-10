"""
Modèle 8 — CNN 1D sur signal EEG brut (extension E6)
====================================================
Famille : réseau convolutif temporel (deep learning).

Principe
--------
Le signal brut d'un essai (~7 872 échantillons à 512 Hz) est normalisé puis
passé dans 4 blocs Conv1d → BatchNorm → ReLU → MaxPool, suivis d'un pooling
global et d'une couche dense 64 → 2. Le réseau apprend directement les motifs
temporels, sans extraction manuelle de caractéristiques.

Entrée  : tenseur (1, 7680) — signal recadré / complété à 15 s.
Sortie  : 2 logits (Repos calme, Concentration).
Statut  : code complet fourni, **non entraîné** dans les résultats affichés.
          Les métriques ne sont donc pas revendiquées tant que la commande
          ci-dessous n'a pas été exécutée.

Exécution (CPU possible, plusieurs minutes) :
    python -m eeg_models.cnn1d --epochs 20
    python -m eeg_models.cnn1d --epochs 2 --max-subjects 8   # test rapide
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TARGET_LEN = 7680  # 15 s à 512 Hz


def build_model(n_classes: int = 2):
    """Construit l'architecture CNN 1D (import torch différé)."""
    import torch.nn as nn

    class EEG1DNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=31, padding=15, bias=False),
                nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=15, padding=7, bias=False),
                nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=7, padding=3, bias=False),
                nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(64), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.5), nn.Linear(64, 32), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(32, n_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return EEG1DNet()


def _prepare(signals: List[np.ndarray]) -> np.ndarray:
    """Recadre / complète chaque signal à TARGET_LEN puis normalise (z-score)."""
    out = np.zeros((len(signals), 1, TARGET_LEN), dtype=np.float32)
    for i, sig in enumerate(signals):
        s = np.asarray(sig, dtype=np.float64)
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        if s.size >= TARGET_LEN:
            s = s[:TARGET_LEN]
        else:
            s = np.pad(s, (0, TARGET_LEN - s.size), mode="constant")
        std = s.std()
        if std > 1e-9:
            s = (s - s.mean()) / std
        out[i, 0, :] = s.astype(np.float32)
    return out


def load_raw_dataset(refresh: bool = False):
    """Charge les signaux bruts réels et met en cache le tenseur préparé."""
    from src.config import DATASET_DIR
    from src.data_loader import load_raw_trials

    cache = PROJECT_ROOT / "eeg_models" / ".cache_raw.npz"
    if cache.exists() and not refresh:
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["groups"]
    signals, y, groups = load_raw_trials(DATASET_DIR)
    if not signals:
        raise RuntimeError("Aucun signal brut chargé — vérifier DATASET_DIR.")
    X = _prepare(signals)
    np.savez_compressed(cache, X=X, y=y, groups=np.asarray(groups, dtype=object))
    return X, y, groups


def train_loso(epochs: int = 20, batch_size: int = 32, lr: float = 1e-3,
               max_subjects: Optional[int] = None, seed: int = 42) -> float:
    """Entraîne et évalue le CNN 1D en Leave-One-Subject-Out."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import balanced_accuracy_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y, groups = load_raw_dataset()
    subjects = sorted(np.unique(groups).tolist())
    if max_subjects:
        subjects = subjects[:max_subjects]

    fold_scores = []
    for fold, subj in enumerate(subjects, 1):
        te = groups == subj
        tr = ~te
        ds_tr = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.int64)))
        ds_te = TensorDataset(torch.from_numpy(X[te]), torch.from_numpy(y[te].astype(np.int64)))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
        dl_te = DataLoader(ds_te, batch_size=batch_size)

        model = build_model()
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for xb, yb in dl_tr:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        preds, truth = [], []
        with torch.no_grad():
            for xb, yb in dl_te:
                preds.extend(model(xb).argmax(dim=1).tolist())
                truth.extend(yb.tolist())
        ba = balanced_accuracy_score(truth, preds)
        fold_scores.append(ba)
        if fold % 10 == 0 or fold == len(subjects):
            print(f"  pli {fold:>3}/{len(subjects)} — sujet {subj} — BA={ba:.3f}")

    print(f"\nCNN 1D — BA LOSO moyenne : {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    return float(np.mean(fold_scores))


def train_final(epochs: int = 25, batch_size: int = 32, lr: float = 1e-3, seed: int = 42) -> Path:
    """Entraîne un modèle final sur tous les essais et sauvegarde les poids."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    X, y, _ = load_raw_dataset()
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    out = PROJECT_ROOT / "models" / "CNN1D.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "target_len": TARGET_LEN,
                "n_classes": 2, "trained": True}, out)
    print(f"Poids CNN 1D sauvegardés : {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="CNN 1D sur signal EEG brut (LOSO)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    train_loso(args.epochs, args.batch_size, args.lr, args.max_subjects)
    if not args.no_save and not args.max_subjects:
        train_final(args.epochs, args.batch_size, args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
