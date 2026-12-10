
"""Script d'entraînement / évaluation (E1-E5 simplifié) avec validation LOSO.

Usage:
    python -m src.train --data "C:\...\Dataset_BrainLinkPro"
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import DATASET_DIR, PROJECT_ROOT, RANDOM_STATE, LABEL_NAMES
from .data_loader import load_power_features
from .classic_models import run_all_classic_models, evaluate_feature_selection_loso, evaluate_model_loso, get_models
from .preprocess import compute_metrics


def plot_confusion(cm, labels, title, outpath):
    fig, ax = plt.subplots(figsize=(4.5,4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels, ylabel='Vrai label', xlabel='Label prédit', title=title)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: dict, outpath: Path):
    names = list(results.keys())
    baccs = [results[n]["global"].get("balanced_accuracy", 0) for n in names]
    accs = [results[n]["global"].get("accuracy", 0) for n in names]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(names)*1.2), 4.5))
    ax.bar(x - w/2, baccs, w, label='Balanced Accuracy')
    ax.bar(x + w/2, accs, w, label='Accuracy')
    ax.set_ylabel('Score')
    ax.set_title('Comparaison des modèles (validation LOSO)')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_subject_bacc(folds: list, title: str, outpath: Path):
    subjects = [f['subject'] for f in folds]
    baccs = [f['balanced_accuracy'] for f in folds]
    fig, ax = plt.subplots(figsize=(max(10, len(subjects)*0.25), 4))
    ax.bar(range(len(subjects)), baccs, color='#4C78A8')
    ax.axhline(np.mean(baccs), color='red', linestyle='--', label=f"Moyenne={np.mean(baccs):.3f}")
    ax.set_ylabel('Balanced Accuracy')
    ax.set_xlabel('Participant (test LOSO)')
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    if len(subjects) <= 40:
        ax.set_xticks(range(len(subjects)))
        ax.set_xticklabels(subjects, rotation=90, fontsize=7)
    else:
        ax.set_xticks([])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=str(DATASET_DIR), help='Dossier Dataset_BrainLinkPro')
    parser.add_argument('--out', type=str, default=str(PROJECT_ROOT / 'results'), help='Dossier de sortie')
    parser.add_argument('--max-subjects', type=int, default=0, help='Limiter le nombre de sujets (0=tous)')
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / 'models').mkdir(parents=True, exist_ok=True)

    print('=== Chargement des features (Puissance_Bandes + Indicateurs) ===')
    X, y, groups, feature_names = load_power_features(data_dir)
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]} | Sujets: {len(np.unique(groups))}")
    print(f"Classes: { {LABEL_NAMES[int(k)]: int(v) for k,v in zip(*np.unique(y, return_counts=True))} }")

    if X.shape[0] == 0:
        print("ERREUR: aucune donnée chargée. Vérifiez le chemin du dataset.")
        return 1

    # Optionally limit subjects for a quick run
    if args.max_subjects and args.max_subjects > 0:
        keep_subj = sorted(np.unique(groups))[:args.max_subjects]
        mask = np.isin(groups, keep_subj)
        X, y, groups = X[mask], y[mask], groups[mask]
        print(f"[Quick mode] Limité à {len(keep_subj)} sujets -> {X.shape[0]} samples")

    # Save feature names
    with open(out_dir / 'feature_names.json', 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    print('\n=== E1/E4: Comparaison des modèles classiques (LOSO) ===')
    results = run_all_classic_models(X, y, groups, random_state=RANDOM_STATE)

    # E3: feature selection (Mutual Info + SVM)
    print('\n=== E3: Sélection de caractéristiques (Mutual Info, k=20) + SVM (LOSO) ===')
    res_fs = evaluate_feature_selection_loso(X, y, groups, k=20, random_state=RANDOM_STATE)
    results['SVM_MI_top20'] = res_fs
    g = res_fs['global']
    print(f"    -> BA={g.get('balanced_accuracy',0):.3f} Acc={g.get('accuracy',0):.3f} F1={g.get('f1_macro',0):.3f}")

    # Pick best model by balanced accuracy
    best_name = max(results.keys(), key=lambda n: results[n]['global'].get('balanced_accuracy', 0))
    best = results[best_name]
    print(f"\n=== Meilleur modèle: {best_name} (BA={best['global'].get('balanced_accuracy',0):.3f}) ===")

    # Train final model on ALL data (for deployment/GUI)
    print('Entraînement du modèle final sur toutes les données...')
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.base import clone
    models = get_models(random_state=RANDOM_STATE)
    # handle fs model
    if best_name == 'SVM_MI_top20':
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        from sklearn.svm import SVC
        final_model = Pipeline([
            ('scaler', StandardScaler()),
            ('select', SelectKBest(mutual_info_classif, k=min(20, X.shape[1]))),
            ('clf', SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=RANDOM_STATE))
        ])
    else:
        base = models[best_name]
        final_model = Pipeline([('scaler', StandardScaler()), ('clf', clone(base))])
    final_model.fit(X, y)

    model_path = PROJECT_ROOT / 'models' / 'best_model.joblib'
    if args.max_subjects and args.max_subjects > 0:
        print("[Quick mode] Modèle final non sauvegardé : le modèle déployé models/best_model.joblib est préservé.")
    else:
        joblib.dump({
            'model': final_model,
            'model_name': best_name,
            'feature_names': feature_names,
            'label_names': LABEL_NAMES,
            'classes': [0, 1],
            'loso_balanced_accuracy': best['global'].get('balanced_accuracy'),
        }, model_path)
        print(f"Modèle sauvegardé: {model_path}")

    # Save summary
    summary = {}
    for name, res in results.items():
        g = res['global']
        summary[name] = {
            'balanced_accuracy': g.get('balanced_accuracy', 0),
            'accuracy': g.get('accuracy', 0),
            'precision_macro': g.get('precision_macro', 0),
            'recall_macro': g.get('recall_macro', 0),
            'sensitivity': g.get('sensitivity', 0),
            'specificity': g.get('specificity', 0),
            'f1_macro': g.get('f1_macro', 0),
            'mcc': g.get('mcc', 0),
            'confusion_matrix': [[g.get('tn',0), g.get('fp',0)], [g.get('fn',0), g.get('tp',0)]],
            'n_subjects': res.get('n_subjects', 0),
            'mean_subject_balanced_accuracy': res.get('mean_subject_balanced_accuracy', 0),
            'std_subject_balanced_accuracy': res.get('std_subject_balanced_accuracy', 0),
            'time_seconds': res.get('time_seconds', 0),
        }
    summary['best_model'] = best_name
    summary['n_samples'] = int(X.shape[0])
    summary['n_features'] = int(X.shape[1])
    summary['n_subjects'] = int(len(np.unique(groups)))
    with open(out_dir / 'results_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Plots
    labels = [LABEL_NAMES[0], LABEL_NAMES[1]]
    plot_model_comparison(results, out_dir / 'comparaison_modeles.png')

    # confusion matrix for best model
    g = best['global']
    cm_best = np.array([[g.get('tn',0), g.get('fp',0)], [g.get('fn',0), g.get('tp',0)]])
    plot_confusion(cm_best, labels, f'Matrice de confusion (LOSO) - {best_name}', out_dir / 'confusion_best.png')
    plot_subject_bacc(best['folds'], f'Balanced Accuracy par participant - {best_name}', out_dir / 'bacc_par_participant.png')

    # also save per-model confusion
    for name, res in results.items():
        g = res['global']
        cm = np.array([[g.get('tn',0), g.get('fp',0)], [g.get('fn',0), g.get('tp',0)]])
        safe = "".join(c if c.isalnum() or c in '-_' else '_' for c in name)
        plot_confusion(cm, labels, f'Confusion - {name}', out_dir / f'confusion_{safe}.png')

    # text report
    report_lines = []
    report_lines.append('RÉSULTATS - CLASSIFICATION EEG (Repos calme vs Concentration)')
    report_lines.append('=' * 60)
    report_lines.append(f"Dataset: {data_dir}")
    report_lines.append(f"Echantillons: {X.shape[0]} | Features: {X.shape[1]} | Sujets: {len(np.unique(groups))}")
    report_lines.append('')
    report_lines.append('Comparaison des modèles (validation Leave-One-Subject-Out):')
    header = f"{'Modèle':<22} {'BA':>8} {'Acc':>8} {'F1':>8} {'MCC':>8} {'Sens':>8} {'Spec':>8} {'Temps(s)':>9}"
    report_lines.append(header)
    report_lines.append('-'*len(header))
    for name, res in results.items():
        g = res['global']
        report_lines.append(f"{name:<22} {g.get('balanced_accuracy',0):>8.3f} {g.get('accuracy',0):>8.3f} {g.get('f1_macro',0):>8.3f} {g.get('mcc',0):>8.3f} {g.get('sensitivity',0):>8.3f} {g.get('specificity',0):>8.3f} {res.get('time_seconds',0):>9.1f}")
    report_lines.append('')
    report_lines.append(f"Meilleur modèle: {best_name}")
    report_lines.append(f"Matrice de confusion globale ({best_name}) [lignes=vrai, colonnes=prédit] (Repos, Concentration):")
    report_lines.append(str(cm_best))
    report = '\n'.join(report_lines)
    print('\n' + report)
    with open(out_dir / 'rapport.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\nRésultats sauvegardés dans: {out_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
