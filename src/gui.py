
"""Interface graphique: classification EEG Repos calme vs Concentration.

Lancer:
    python -m src.gui
"""
from __future__ import annotations
import os
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .config import DATASET_DIR, TEST_DIR, PROJECT_ROOT, LABEL_NAMES, FS_RAW, BANDES
from .data_loader import load_single_xlsx, extract_features_from_record, participant_id_from_name
from .stft_features import compute_log_stft


MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RESULTS_SUMMARY = PROJECT_ROOT / "results" / "results_summary.json"


class EEGApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Classification EEG - Repos calme vs Concentration (BrainLink Pro)")
        self.geometry("1320x860")
        self.minsize(1100, 720)

        self.model_bundle = None
        self.current_record = None
        self.current_path = None

        self._build_ui()
        self._try_load_model()

    def _build_ui(self):
        # Top bar
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Modèle :").pack(side=tk.LEFT, padx=(4, 2))
        self.model_choice = tk.StringVar(value="")
        self.model_combo = ttk.Combobox(top, textvariable=self.model_choice, width=26, state="readonly")
        self.model_combo.pack(side=tk.LEFT, padx=2)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        ttk.Button(top, text="Charger...", command=self.load_model_dialog).pack(side=tk.LEFT, padx=4)
        self.model_label = ttk.Label(top, text="Modèle: non chargé", foreground="#a33")
        self.model_label.pack(side=tk.LEFT, padx=6)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Button(top, text="Ouvrir un fichier Excel (.xlsx)...", command=self.open_file).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Ouvrir dossier Test/...", command=self.open_test_folder).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Ouvrir Dataset...", command=self.open_dataset_folder).pack(side=tk.LEFT, padx=4)

        self.file_label = ttk.Label(top, text="Aucun fichier chargé")
        self.file_label.pack(side=tk.LEFT, padx=10)

        # Main paned
        main = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # Left: controls + prediction
        left = ttk.Frame(main, padding=6)
        main.add(left, weight=1)

        pred_frame = ttk.LabelFrame(left, text="Prédiction", padding=10)
        pred_frame.pack(fill=tk.X, pady=4)

        self.pred_var = tk.StringVar(value="—")
        self.conf_var = tk.StringVar(value="")
        self.detail_var = tk.StringVar(value="Chargez un modèle puis un fichier Excel.")

        ttk.Label(pred_frame, text="État prédit :", font=("Segoe UI", 11)).pack(anchor="w")
        self.pred_label = ttk.Label(pred_frame, textvariable=self.pred_var, font=("Segoe UI", 22, "bold"))
        self.pred_label.pack(anchor="w", pady=(2,2))
        ttk.Label(pred_frame, textvariable=self.conf_var, font=("Segoe UI", 11)).pack(anchor="w")
        ttk.Label(pred_frame, textvariable=self.detail_var, wraplength=360, justify=tk.LEFT).pack(anchor="w", pady=(8,0))

        ttk.Button(pred_frame, text="Lancer la prédiction", command=self.predict_current).pack(anchor="w", pady=10)

        # Info frame
        info_frame = ttk.LabelFrame(left, text="Informations enregistrement", padding=10)
        info_frame.pack(fill=tk.X, pady=4)
        self.info_text = tk.Text(info_frame, height=10, width=42, wrap=tk.WORD, font=("Consolas", 9))
        self.info_text.pack(fill=tk.BOTH, expand=True)
        self._set_info("Aucun fichier chargé.")

        # Actions
        act = ttk.LabelFrame(left, text="Actions", padding=10)
        act.pack(fill=tk.X, pady=4)
        ttk.Button(act, text="Entraîner / réévaluer (LOSO)", command=self.run_training_dialog).pack(fill=tk.X, pady=2)
        ttk.Button(act, text="Casque en direct (Bluetooth)", command=self.open_live_window).pack(fill=tk.X, pady=2)
        ttk.Button(act, text="Afficher résultats (rapport)", command=self.show_results).pack(fill=tk.X, pady=2)
        ttk.Button(act, text="Exporter la figure", command=self.export_figure).pack(fill=tk.X, pady=2)

        # Right: plots
        right = ttk.Frame(main, padding=6)
        main.add(right, weight=4)

        self.fig = Figure(figsize=(10.5, 7.5), dpi=100)
        self.ax_raw = self.fig.add_subplot(2, 2, 1)
        self.ax_spec = self.fig.add_subplot(2, 2, 2)
        self.ax_band = self.fig.add_subplot(2, 2, 3)
        self.ax_ind = self.fig.add_subplot(2, 2, 4)
        self.fig.tight_layout(pad=2.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Status bar
        self.status = tk.StringVar(value="Prêt.")
        status_bar = ttk.Label(self, textvariable=self.status, relief=tk.SUNKEN, anchor="w", padding=4)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _set_info(self, text):
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert(tk.END, text)

    def _list_model_files(self):
        models_dir = PROJECT_ROOT / "models"
        if not models_dir.exists():
            return []
        files = sorted(models_dir.glob("*.joblib"))
        # put best_model first
        files.sort(key=lambda f: (f.name != "best_model.joblib", f.name.lower()))
        return files

    def _try_load_model(self):
        files = self._list_model_files()
        names = [f.name for f in files]
        self.model_combo["values"] = names
        if files:
            # select best_model if present else first
            preferred = next((f for f in files if f.name == "best_model.joblib"), files[0])
            self.model_choice.set(preferred.name)
            self._load_model_path(preferred)
        else:
            self.model_label.config(text="Modèle: non chargé (entraîner d'abord)", foreground="#a33")

    def _on_model_selected(self, event=None):
        name = self.model_choice.get()
        if not name:
            return
        path = PROJECT_ROOT / "models" / name
        if path.exists():
            self._load_model_path(path)
            if self.current_record is not None:
                self.predict_current()

    def _load_model_path(self, path):
        try:
            self.model_bundle = joblib.load(path)
            name = self.model_bundle.get("model_name", path.stem)
            ba = self.model_bundle.get("loso_balanced_accuracy")
            suffix = f" (BA LOSO={ba:.3f})" if isinstance(ba, (int, float)) else ""
            self.model_label.config(text=f"Modèle: {name}{suffix}", foreground="#1a6b1a")
            self.status.set(f"Modèle chargé: {path.name}")
            return True
        except Exception as e:
            self.model_bundle = None
            self.model_label.config(text=f"Erreur modèle: {e}", foreground="#a33")
            return False

    def load_model_dialog(self):
        p = filedialog.askopenfilename(title="Choisir un modèle .joblib",
                                       initialdir=str(PROJECT_ROOT / "models"),
                                       filetypes=[("Joblib model", "*.joblib"), ("All", "*.*")])
        if not p:
            return
        if self._load_model_path(Path(p)):
            names = list(self.model_combo["values"])
            if Path(p).name not in names:
                names.append(Path(p).name)
                self.model_combo["values"] = names
            self.model_choice.set(Path(p).name)
            if self.current_record is not None:
                self.predict_current()

    def open_file(self):
        p = filedialog.askopenfilename(title="Choisir un enregistrement EEG (.xlsx)",
                                       initialdir=str(DATASET_DIR if DATASET_DIR.exists() else PROJECT_ROOT),
                                       filetypes=[("Excel", "*.xlsx"), ("All", "*.*")])
        if not p:
            return
        self.load_record(Path(p))

    def open_test_folder(self):
        d = filedialog.askdirectory(title="Choisir le dossier Test", initialdir=str(TEST_DIR.parent if TEST_DIR.exists() else PROJECT_ROOT))
        if not d:
            return
        # pick a file inside
        p = Path(d)
        files = sorted(list(p.rglob("*.xlsx")))
        if not files:
            messagebox.showwarning("Aucun fichier", "Aucun .xlsx trouvé dans ce dossier.")
            return
        # ask user to pick one
        self._pick_file_from_list(files, title="Choisir un fichier du dossier Test")

    def open_dataset_folder(self):
        d = filedialog.askdirectory(title="Choisir le dossier Dataset", initialdir=str(DATASET_DIR.parent if DATASET_DIR.exists() else PROJECT_ROOT))
        if not d:
            return
        p = Path(d)
        files = sorted(list(p.rglob("*.xlsx")))
        if not files:
            messagebox.showwarning("Aucun fichier", "Aucun .xlsx trouvé dans ce dossier.")
            return
        self._pick_file_from_list(files, title="Choisir un fichier du dataset")

    def _pick_file_from_list(self, files, title="Choisir un fichier"):
        win = tk.Toplevel(self)
        win.title(title)
        win.geometry("700x500")
        ttk.Label(win, text=f"{len(files)} fichiers trouvés. Double-cliquez pour ouvrir.").pack(anchor="w", padx=8, pady=6)
        lb = tk.Listbox(win, font=("Consolas", 9))
        lb.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        for f in files:
            try:
                rel = f.relative_to(f.parents[2])
            except Exception:
                rel = f.name
            lb.insert(tk.END, str(rel))

        def on_open(evt=None):
            sel = lb.curselection()
            if not sel:
                return
            idx = sel[0]
            win.destroy()
            self.load_record(files[idx])

        lb.bind('<Double-Button-1>', on_open)
        ttk.Button(win, text="Ouvrir", command=on_open).pack(pady=6)

    def load_record(self, path: Path):
        try:
            rec = load_single_xlsx(path)
            self.current_record = rec
            self.current_path = path
            self.file_label.config(text=path.name)
            self.status.set(f"Chargé: {path}")
            self._update_info(rec, path)
            self._plot_record(rec, path)
            # auto predict if model loaded
            if self.model_bundle is not None:
                self.predict_current()
            else:
                self.pred_var.set("—")
                self.conf_var.set("Modèle non chargé.")
                self.pred_label.config(foreground="#555")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Erreur", f"Impossible de lire le fichier:\n{e}")

    def _update_info(self, rec, path: Path):
        info = []
        info.append(f"Fichier: {path.name}")
        info.append(f"Participant: {participant_id_from_name(path.name)}")
        meta = rec.get('meta', pd.DataFrame())
        if meta is not None and not meta.empty:
            row = meta.iloc[0].to_dict()
            for k in ['Classe','Duree_s','Nombre_Essais','Fs_EEG_Hz']:
                if k in row:
                    info.append(f"{k}: {row[k]}")
        raw = rec.get('raw', pd.DataFrame())
        if raw is not None and not raw.empty:
            info.append(f"EEG brut: {len(raw)} échantillons")
            if 'Essai' in raw.columns:
                info.append(f"Essais (brut): {sorted(raw['Essai'].dropna().unique().tolist())}")
        pw = rec.get('power', pd.DataFrame())
        if pw is not None and not pw.empty:
            info.append(f"Puissance bandes: {len(pw)} paquets")
        ind = rec.get('ind', pd.DataFrame())
        if ind is not None and not ind.empty:
            info.append(f"Indicateurs: {len(ind)} lignes")
        self._set_info("\n".join(info))

    def _plot_record(self, rec, path: Path):
        self.fig.clf()
        ax_raw = self.fig.add_subplot(2, 2, 1)
        ax_spec = self.fig.add_subplot(2, 2, 2)
        ax_band = self.fig.add_subplot(2, 2, 3)
        ax_ind = self.fig.add_subplot(2, 2, 4)

        raw = rec.get('raw', pd.DataFrame())
        pw = rec.get('power', pd.DataFrame())
        ind = rec.get('ind', pd.DataFrame())

        # 1) Raw EEG (concatenate trials or show first)
        if raw is not None and not raw.empty and 'EEG_Brut' in raw.columns:
            if 'Temps_s' in raw.columns and 'Essai' in raw.columns:
                # plot first trial for clarity, and overlay others lightly
                essais = sorted(raw['Essai'].dropna().unique().tolist())
                for i, e in enumerate(essais):
                    g = raw[raw['Essai'] == e]
                    t = pd.to_numeric(g['Temps_s'], errors='coerce').to_numpy()
                    s = pd.to_numeric(g['EEG_Brut'], errors='coerce').to_numpy()
                    alpha = 1.0 if i == 0 else 0.35
                    lw = 0.8 if i == 0 else 0.5
                    ax_raw.plot(t, s, linewidth=lw, alpha=alpha, label=f'Essai {int(e)}')
                ax_raw.set_title('Signal EEG brut (par essai)')
                if len(essais) <= 6:
                    ax_raw.legend(fontsize=7, loc='upper right')
            else:
                s = pd.to_numeric(raw['EEG_Brut'], errors='coerce').dropna().to_numpy()
                ax_raw.plot(s, linewidth=0.7)
                ax_raw.set_title('Signal EEG brut')
            ax_raw.set_xlabel('Temps (s)')
            ax_raw.set_ylabel('Amplitude')
        else:
            ax_raw.text(0.5,0.5,'Pas de signal brut', ha='center', va='center')
            ax_raw.set_title('Signal EEG brut')
        ax_raw.grid(True, alpha=0.3)

        # 2) Log-STFT spectrogram from first trial raw
        plotted_spec = False
        if raw is not None and not raw.empty and 'EEG_Brut' in raw.columns:
            try:
                if 'Essai' in raw.columns:
                    e0 = sorted(raw['Essai'].dropna().unique().tolist())[0]
                    g = raw[raw['Essai'] == e0]
                else:
                    g = raw
                sig = pd.to_numeric(g['EEG_Brut'], errors='coerce').dropna().to_numpy(dtype=float)
                if sig.size > 32:
                    S_log, freqs, times = compute_log_stft(sig, fs=FS_RAW)
                    im = ax_spec.pcolormesh(times, freqs, S_log, shading='gouraud', cmap='turbo')
                    ax_spec.set_title('Log-STFT (essai 1)')
                    ax_spec.set_xlabel('Temps (s)')
                    ax_spec.set_ylabel('Fréquence (Hz)')
                    self.fig.colorbar(im, ax=ax_spec, fraction=0.046, pad=0.04)
                    plotted_spec = True
            except Exception as e:
                ax_spec.text(0.5,0.5,f'STFT erreur:\n{e}', ha='center', va='center', fontsize=8)
        if not plotted_spec:
            ax_spec.text(0.5,0.5,'Pas de données pour STFT', ha='center', va='center')
            ax_spec.set_title('Log-STFT')

        # 3) Band powers mean per trial
        if pw is not None and not pw.empty:
            bands_present = [b for b in BANDES if b in pw.columns]
            if bands_present:
                if 'Essai' in pw.columns:
                    means = pw.groupby('Essai')[bands_present].mean(numeric_only=True)
                    x = np.arange(len(bands_present))
                    width = 0.8 / max(len(means), 1)
                    for i, (essai, row) in enumerate(means.iterrows()):
                        ax_band.bar(x + i*width, row.values.astype(float), width, label=f'Essai {int(essai)}')
                    ax_band.set_xticks(x + width*(len(means)-1)/2)
                    ax_band.set_xticklabels(bands_present, rotation=30, ha='right', fontsize=8)
                    if len(means) <= 6:
                        ax_band.legend(fontsize=7)
                else:
                    vals = [pd.to_numeric(pw[b], errors='coerce').mean() for b in bands_present]
                    ax_band.bar(bands_present, vals)
                    ax_band.tick_params(axis='x', rotation=30)
                ax_band.set_title('Puissance moyenne par bande')
                ax_band.set_ylabel('Puissance')
            else:
                ax_band.text(0.5,0.5,'Colonnes bandes absentes', ha='center', va='center')
        else:
            ax_band.text(0.5,0.5,'Pas de données de puissance', ha='center', va='center')
            ax_band.set_title('Puissance par bande')
        ax_band.grid(True, axis='y', alpha=0.3)

        # 4) Attention / Meditation
        if ind is not None and not ind.empty and 'Indicateur' in ind.columns and 'Valeur' in ind.columns:
            for name, marker in [('Attention', 'o'), ('Meditation', 's')]:
                sub = ind[ind['Indicateur'].astype(str).str.lower() == name.lower()]
                if not sub.empty:
                    v = pd.to_numeric(sub['Valeur'], errors='coerce').to_numpy()
                    ax_ind.plot(v, marker=marker, linewidth=1.2, markersize=3, label=name)
            ax_ind.set_ylim(0, 100)
            ax_ind.set_title('Indicateurs Attention / Méditation')
            ax_ind.set_xlabel('Mesure')
            ax_ind.set_ylabel('Score (0-100)')
            ax_ind.legend()
        else:
            ax_ind.text(0.5,0.5,'Pas d\'indicateurs', ha='center', va='center')
            ax_ind.set_title('Attention / Méditation')
        ax_ind.grid(True, alpha=0.3)

        self.fig.suptitle(f"{path.name}", fontsize=10)
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    def predict_current(self):
        if self.model_bundle is None:
            messagebox.showwarning("Modèle manquant", "Aucun modèle chargé. Entraînez un modèle d'abord (menu Actions) ou chargez un fichier .joblib.")
            return
        if self.current_record is None:
            messagebox.showwarning("Fichier manquant", "Chargez d'abord un fichier Excel (.xlsx).")
            return
        try:
            model = self.model_bundle['model']
            feature_names = self.model_bundle['feature_names']
            label_names = self.model_bundle.get('label_names', LABEL_NAMES)

            X = extract_features_from_record(self.current_record, feature_names)
            if X.shape[0] == 0:
                self.pred_var.set("Indéterminé")
                self.conf_var.set("Aucune feature extraite.")
                return
            # predict per trial then majority vote
            preds = model.predict(X)
            # probabilities if available
            probas = None
            if hasattr(model, 'predict_proba'):
                try:
                    probas = model.predict_proba(X)
                except Exception:
                    probas = None
            # majority vote
            vals, counts = np.unique(preds.astype(int), return_counts=True)
            maj = int(vals[np.argmax(counts)])
            maj_name = label_names.get(maj, str(maj))

            # resolve classes_ (Pipeline stores it on the final estimator)
            classes_attr = getattr(model, 'classes_', None)
            if classes_attr is None and hasattr(model, 'named_steps'):
                clf = model.named_steps.get('clf', model.named_steps.get('classifier'))
                classes_attr = getattr(clf, 'classes_', None) if clf is not None else None
            classes = list(classes_attr) if classes_attr is not None else [0, 1]

            conf_text = ""
            if probas is not None:
                mean_p = np.mean(probas, axis=0)
                p0 = float(mean_p[classes.index(0)]) if 0 in classes and len(mean_p) > classes.index(0) else 0.0
                p1 = float(mean_p[classes.index(1)]) if 1 in classes and len(mean_p) > classes.index(1) else 0.0
                conf = max(p0, p1) * 100
                conf_text = f"Confiance moyenne: {conf:.1f}%  (Repos calme={p0*100:.1f}%, Concentration={p1*100:.1f}%)"
            else:
                conf = (np.max(counts) / len(preds)) * 100
                conf_text = f"Vote majoritaire sur {len(preds)} essai(s): {conf:.0f}%"

            self.pred_var.set(maj_name)
            self.conf_var.set(conf_text)
            color = "#1a6b1a" if maj == 0 else "#b35a00"  # green rest, orange concentration
            self.pred_label.config(foreground=color)

            detail = [f"Essais analysés: {len(preds)}"]
            for i, p in enumerate(preds.astype(int)):
                n = label_names.get(p, str(p))
                if probas is not None:
                    pi = float(probas[i][classes.index(p)]) if p in classes and len(probas[i]) > classes.index(p) else 0.0
                    detail.append(f"  Essai {i+1}: {n} ({pi*100:.1f}%)")
                else:
                    detail.append(f"  Essai {i+1}: {n}")
            # ground truth hint from filename/meta
            meta = self.current_record.get('meta', pd.DataFrame())
            true_label = None
            if meta is not None and not meta.empty and 'Classe' in meta.columns:
                true_label = str(meta.iloc[0]['Classe'])
            else:
                name = self.current_path.name.lower() if self.current_path else ''
                if 'repos' in name:
                    true_label = 'Repos_calme'
                elif 'concentration' in name:
                    true_label = 'Concentration'
            if true_label:
                detail.append(f"\nVérité terrain (fichier): {true_label}")
                ok = (true_label.lower().startswith('repos') and maj == 0) or (true_label.lower().startswith('concentr') and maj == 1)
                detail.append("Résultat: " + ("CORRECT" if ok else "INCORRECT"))
            self.detail_var.set("\n".join(detail))
            self.status.set(f"Prédiction: {maj_name} ({conf_text})")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Erreur prédiction", str(e))

    def open_live_window(self):
        """Ouvre la fenêtre de connexion Bluetooth temps réel."""
        from .live_gui import LiveWindow

        model_file = "best_model"
        if self.model_bundle is not None:
            model_file = Path(self.model_choice.get()).stem or "best_model"
        LiveWindow(self, model_file=model_file)

    def run_training_dialog(self):
        if not DATASET_DIR.exists():
            messagebox.showwarning("Dataset introuvable", f"Dossier dataset introuvable:\n{DATASET_DIR}\n\nModifiez src/config.py (DATASET_DIR).")
            return
        ans = messagebox.askyesno(
            "Entraînement LOSO",
            "Lancer l'entraînement/évaluation LOSO sur le dataset complet ?\n\n"
            "Cela peut prendre plusieurs minutes (93 sujets x modèles).\n"
            "La fenêtre peut sembler inactive pendant le calcul.\n\n"
            "Conseil: pour un test rapide, utilisez la ligne de commande:\n"
            "python -m src.train --max-subjects 10"
        )
        if not ans:
            return
        self.status.set("Entraînement en cours... (patientez)")
        self.update_idletasks()
        def worker():
            try:
                import subprocess, sys
                cmd = [sys.executable, '-m', 'src.train', '--data', str(DATASET_DIR), '--out', str(PROJECT_ROOT / 'results')]
                proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
                out = proc.stdout + "\n" + proc.stderr
                def done():
                    self._try_load_model()
                    self.show_text_window("Résultat entraînement", out[-15000:])
                    self.status.set("Entraînement terminé.")
                self.after(0, done)
            except Exception as e:
                err = traceback.format_exc()
                self.after(0, lambda: messagebox.showerror("Erreur entraînement", err))
        threading.Thread(target=worker, daemon=True).start()

    def show_results(self):
        report = PROJECT_ROOT / 'results' / 'rapport.txt'
        if report.exists():
            txt = report.read_text(encoding='utf-8', errors='ignore')
            self.show_text_window('Rapport résultats (LOSO)', txt)
        else:
            # try quick
            report2 = PROJECT_ROOT / 'results_quick' / 'rapport.txt'
            if report2.exists():
                txt = report2.read_text(encoding='utf-8', errors='ignore')
                self.show_text_window('Rapport résultats (quick)', txt)
            else:
                messagebox.showinfo("Aucun résultat", "Aucun rapport trouvé. Lancez d'abord l'entraînement.")

    def show_text_window(self, title, text):
        win = tk.Toplevel(self)
        win.title(title)
        win.geometry("900x650")
        txtw = tk.Text(win, wrap=tk.NONE, font=("Consolas", 9))
        ysb = ttk.Scrollbar(win, orient='vertical', command=txtw.yview)
        xsb = ttk.Scrollbar(win, orient='horizontal', command=txtw.xview)
        txtw.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        txtw.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ysb.pack(side=tk.RIGHT, fill=tk.Y)
        xsb.pack(side=tk.BOTTOM, fill=tk.X)
        txtw.insert('1.0', text)

    def export_figure(self):
        if self.current_path is None:
            messagebox.showwarning("Aucune figure", "Chargez d'abord un fichier.")
            return
        p = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG','*.png')], initialfile='eeg_visualisation.png')
        if not p:
            return
        self.fig.savefig(p, dpi=150)
        self.status.set(f"Figure sauvegardée: {p}")


def main():
    app = EEGApp()
    app.mainloop()


if __name__ == '__main__':
    main()
