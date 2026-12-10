"""
Fenêtre Tkinter « Casque en direct »
=====================================
Connexion Bluetooth du BrainLink Pro, signal, bandes, indicateurs et prédiction.
Cette fenêtre est ouverte depuis l'interface principale (`src.gui`) et utilise
le même module :mod:`src.brainlink` que le tableau de bord web.
"""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .brainlink import client
from .config import BANDES
from .live import predictor

BAND_LABELS = ["Delta", "Theta", "Alpha bas", "Alpha haut", "Beta bas", "Beta haut", "Gamma bas", "Gamma moyen"]
MINT = "#72d6a0"
CYAN = "#4fa8c9"
MUTED = "#899b90"


class LiveWindow(tk.Toplevel):
    def __init__(self, master=None, model_file: str = "best_model"):
        super().__init__(master)
        self.title("BrainLink Pro — Casque en direct")
        self.geometry("1180x800")
        self.minsize(980, 680)

        self._poll_id = None
        self._closed = False
        self._scanning = False

        self._build_ui(model_file)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(200, self._poll)

    # ------------------------------------------------------------------
    def _build_ui(self, model_file: str) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        self.status_var = tk.StringVar(value="Déconnecté")
        ttk.Label(top, text="État :", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(2, 4))
        self.status_label = ttk.Label(top, textvariable=self.status_var, foreground="#a33")
        self.status_label.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(top, text="Appareil :").pack(side=tk.LEFT, padx=(4, 2))
        self.device_choice = tk.StringVar(value="")
        self.device_combo = ttk.Combobox(top, textvariable=self.device_choice, width=34, state="readonly")
        self.device_combo.pack(side=tk.LEFT, padx=2)

        self.btn_scan = ttk.Button(top, text="Scanner", command=self.scan_devices)
        self.btn_scan.pack(side=tk.LEFT, padx=4)

        ttk.Label(top, text="Adresse :").pack(side=tk.LEFT, padx=(8, 2))
        self.address_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.address_var, width=17).pack(side=tk.LEFT, padx=2)

        self.btn_connect = ttk.Button(top, text="Connecter", command=self.connect)
        self.btn_connect.pack(side=tk.LEFT, padx=4)
        self.btn_disconnect = ttk.Button(top, text="Déconnecter", command=self.disconnect, state=tk.DISABLED)
        self.btn_disconnect.pack(side=tk.LEFT, padx=4)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(top, text="Modèle :").pack(side=tk.LEFT, padx=(2, 2))
        self.model_var = tk.StringVar(value=model_file)
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, width=20, state="readonly")
        self.model_combo["values"] = list(predictor.available_models().keys()) or ["best_model"]
        self.model_combo.pack(side=tk.LEFT, padx=2)

        # KPI
        kpi = ttk.Frame(self, padding=(10, 2))
        kpi.pack(side=tk.TOP, fill=tk.X)
        self.kpi_vars = {}
        for key, label in [
            ("attention", "Attention"),
            ("meditation", "Méditation"),
            ("quality", "Qualité du signal"),
            ("samples", "Échantillons EEG"),
            ("packets", "Paquets de bandes"),
        ]:
            box = ttk.LabelFrame(kpi, text=label, padding=8)
            box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            var = tk.StringVar(value="—")
            ttk.Label(box, textvariable=var, font=("Segoe UI", 17, "bold")).pack(anchor="w")
            self.kpi_vars[key] = var

        # Prédition
        pred = ttk.LabelFrame(self, text="Prédiction en temps réel", padding=8)
        pred.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)
        self.pred_var = tk.StringVar(value="Fenêtre en cours…")
        self.pred_meta = tk.StringVar(value="La prédiction démarre après 4 paquets de bandes.")
        ttk.Label(pred, textvariable=self.pred_var, font=("Segoe UI", 20, "bold"), foreground="#0a6b44").pack(side=tk.LEFT, padx=(2, 16))
        ttk.Label(pred, textvariable=self.pred_meta, foreground="#555").pack(side=tk.LEFT, padx=4)

        # Figure
        self.fig = Figure(figsize=(11, 6.2), dpi=100)
        self.fig.patch.set_facecolor("#0d1310")
        self.ax_raw = self.fig.add_subplot(2, 2, 1)
        self.ax_bands = self.fig.add_subplot(2, 2, 2)
        self.ax_ind = self.fig.add_subplot(2, 2, (3, 4))
        self._style_axes()
        self.fig.tight_layout(pad=2.8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

        ttk.Label(
            self,
            text="Le casque ne peut être utilisé que par une seule application à la fois. "
                 "Fermez MATLAB ou NeuroSky avant de connecter cette fenêtre.",
            foreground="#666",
        ).pack(side=tk.BOTTOM, anchor="w", padx=12, pady=(0, 6))

    def _style_axes(self) -> None:
        for ax in (self.ax_raw, self.ax_bands, self.ax_ind):
            ax.set_facecolor("#0b100d")
            ax.tick_params(colors=MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#234334")
            ax.grid(color="#183326", linewidth=0.7, alpha=0.7)
            ax.title.set_color("#cfe6d8")
        self.ax_raw.set_title("Signal EEG brut (512 Hz)", fontsize=9)
        self.ax_bands.set_title("Puissances des bandes", fontsize=9)
        self.ax_ind.set_title("Attention & méditation", fontsize=9)

    # ------------------------------------------------------------------
    def _set_status(self, text: str, color: str = "#555") -> None:
        self.status_var.set(text)
        self.status_label.config(foreground=color)

    def scan_devices(self) -> None:
        if self._scanning:
            return
        self._scanning = True
        self.btn_scan.config(state=tk.DISABLED)
        self._set_status("Scan BLE en cours…", "#a06a00")

        def worker() -> None:
            devices = client.scan(8.0)
            self.after(0, lambda: self._scan_done(devices))

        threading.Thread(target=worker, daemon=True).start()

    def _scan_done(self, devices) -> None:
        self._scanning = False
        self.btn_scan.config(state=tk.NORMAL)
        values = []
        for d in devices:
            name = d["name"] or "Appareil sans nom"
            values.append(f"{name} · {d['address']}")
        self.device_combo["values"] = values
        brain = next((d for d in devices if d["brainlink"]), None)
        if brain:
            self.device_choice.set(f"{brain['name'] or 'BrainLink Pro'} · {brain['address']}")
            self.address_var.set(brain["address"])
            self._set_status("Casque BrainLink détecté", "#0a6b44")
        elif values:
            self.device_choice.set(values[0])
            self.address_var.set(devices[0]["address"])
            self._set_status(f"{len(values)} appareil(s) détecté(s)", "#555")
        else:
            self._set_status("Aucun appareil trouvé — vérifiez le Bluetooth", "#a33")

    def connect(self) -> None:
        address = self.address_var.get().strip()
        if not address and self.device_choice.get():
            address = self.device_choice.get().split("·")[-1].strip()
        client.start(address=address or None)
        self._set_status("Connexion en cours…", "#a06a00")

    def disconnect(self) -> None:
        client.stop()
        self._set_status("Déconnecté", "#555")

    # ------------------------------------------------------------------
    def _poll(self) -> None:
        if self._closed:
            return
        try:
            snap = client.snapshot()
            if snap["status"] == "connected":
                self._set_status(f"Connecté · {snap.get('device') or 'BrainLink Pro'}", "#0a6b44")
                self.btn_disconnect.config(state=tk.NORMAL)
                self.btn_connect.config(state=tk.DISABLED)
            elif snap["status"] in ("scanning", "connecting"):
                self._set_status("Connexion en cours…", "#a06a00")
                self.btn_disconnect.config(state=tk.NORMAL)
                self.btn_connect.config(state=tk.DISABLED)
            elif snap["status"] == "error":
                self._set_status("Erreur de connexion", "#a33")
                self.btn_connect.config(state=tk.NORMAL)
                self.btn_disconnect.config(state=tk.DISABLED)
            else:
                self._set_status("Déconnecté", "#555")
                self.btn_connect.config(state=tk.NORMAL)
                self.btn_disconnect.config(state=tk.DISABLED)

            self._render_kpis(snap)
            self._render_prediction(snap)
            self._render_plots(snap)
        except Exception:
            pass
        self._poll_id = self.after(1000, self._poll)

    def _render_kpis(self, snap) -> None:
        self.kpi_vars["attention"].set("—" if snap["attention"] is None else str(snap["attention"]))
        self.kpi_vars["meditation"].set("—" if snap["meditation"] is None else str(snap["meditation"]))
        quality = snap["quality"]
        self.kpi_vars["quality"].set("—" if quality is None else f"{quality} · {snap['quality_label']}")
        self.kpi_vars["samples"].set(f"{snap['samples']:,}".replace(",", " "))
        self.kpi_vars["packets"].set(str(snap["power_packets"]))

    def _render_prediction(self, snap) -> None:
        window = client.window(10.0)
        model_file = self.model_var.get() or "best_model"
        pred = predictor.predict(window["power"], window["attention"], window["meditation"], model_file)
        if not pred.get("ready"):
            self.pred_var.set("Fenêtre en cours…")
            self.pred_meta.set(pred.get("reason", ""))
            return
        self.pred_var.set(pred["label"])
        conf = pred.get("confidence")
        conf_txt = f" · confiance {conf * 100:.1f} %" if conf is not None else ""
        self.pred_meta.set(f"{pred['n_packets']} paquets · fenêtre 10 s · {pred['model_name']}{conf_txt}")

    def _render_plots(self, snap) -> None:
        self.ax_raw.clear()
        self.ax_bands.clear()
        self.ax_ind.clear()
        self._style_axes()

        if snap["raw"]:
            self.ax_raw.plot(snap["raw_time"], snap["raw"], color=MINT, linewidth=0.9)
            self.ax_raw.fill_between(snap["raw_time"], snap["raw"], color=MINT, alpha=0.10)
        self.ax_raw.set_xlabel("Temps (s)", color=MUTED, fontsize=8)

        if snap["power"]:
            row = snap["power"][-1]
            colors = ["#72d6a0", "#0a9a64", "#9ce9bf", "#3f8f6b", "#087a50", "#2a5a43", "#cff7e0", "#899b90"]
            self.ax_bands.bar(BAND_LABELS, row, color=colors)
            self.ax_bands.tick_params(axis="x", labelrotation=-30)
        self.ax_bands.set_ylabel("Puissance", color=MUTED, fontsize=8)

        att = snap["attention_series"]
        med = snap["meditation_series"]
        if att["values"]:
            self.ax_ind.plot(att["time"], att["values"], color=MINT, linewidth=1.8, label="Attention")
        if med["values"]:
            self.ax_ind.plot(med["time"], med["values"], color=CYAN, linewidth=1.6, linestyle=":", label="Méditation")
        if att["values"] or med["values"]:
            self.ax_ind.set_ylim(0, 100)
            self.ax_ind.legend(facecolor="#0b100d", edgecolor="#234334", labelcolor="#cfe6d8", fontsize=8, loc="upper left")
        self.ax_ind.set_xlabel("Temps (s)", color=MUTED, fontsize=8)

        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    def _on_close(self) -> None:
        self._closed = True
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except Exception:
                pass
        try:
            client.stop()
        except Exception:
            pass
        self.destroy()
