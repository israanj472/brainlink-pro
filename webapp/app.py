"""
webapp.app — Tableau de bord BrainLink Pro
==========================================
Serveur Flask servant l'interface et une API JSON sur les données réelles.

Lancer depuis la racine du projet :
    python -m webapp.app
ou :
    python webapp/app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp import analytics  # noqa: E402
from src.live import predictor as live_predictor  # noqa: E402

# Le Bluetooth n'est disponible que sur la machine locale. En ligne (serveur
# Linux sans adaptateur), on désactive proprement cette fonctionnalité.
REMOTE = os.environ.get("BRAINLINK_REMOTE", "").lower() in {"1", "true", "yes", "on"}
if REMOTE:
    ble_client = None
else:
    from src.brainlink import client as ble_client  # noqa: E402

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 Mo

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
# Contexte commun aux templates
# ---------------------------------------------------------------------------
@app.context_processor
def inject_globals():
    return {
        "dataset_info": analytics.dataset_info(),
        "best_model": analytics.best_model_name(),
        "summary": analytics.results_summary(),
        "live_remote": REMOTE,
    }


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route("/healthz")
def healthz():
    """Sonde légère pour l'hébergeur (pas de lecture de données)."""
    return "ok", 200, {"Content-Type": "text/plain; charset=utf-8"}


@app.route("/")
def page_overview():
    return render_template("overview.html", active="overview")


@app.route("/surveillance")
def page_surveillance():
    return render_template(
        "surveillance.html",
        active="surveillance",
        participants=analytics.participants(),
    )


@app.route("/bandes")
def page_bands():
    return render_template(
        "bands.html",
        active="bands",
        participants=analytics.participants(),
    )


@app.route("/live")
def page_live():
    return render_template(
        "live.html",
        active="live",
        models_available=analytics.available_models(),
        live_remote=REMOTE,
    )


@app.route("/attention")
def page_attention():
    return render_template(
        "cognitive.html",
        active="attention",
        participants=analytics.participants(),
    )


@app.route("/meditation")
def page_meditation():
    return render_template(
        "cognitive.html",
        active="meditation",
        participants=analytics.participants(),
    )


@app.route("/modeles")
def page_models():
    return render_template(
        "models.html",
        active="models",
        models=analytics.models_payload(),
        models_available=analytics.available_models(),
    )


@app.route("/resultats")
def page_results():
    return render_template(
        "results.html",
        active="results",
        participants=analytics.participants(),
        models_available=analytics.available_models(),
        models=analytics.models_payload(),
    )


@app.route("/apropos")
def page_about():
    return render_template("about.html", active="about")


# ---------------------------------------------------------------------------
# API JSON
# ---------------------------------------------------------------------------
@app.route("/api/overview")
def api_overview():
    info = analytics.dataset_info()
    summary = analytics.results_summary()
    payload = {
        "dataset": info,
        "best_model": analytics.best_model_name(),
        "n_models_trained": sum(1 for m in analytics.models_payload() if m["trained"]),
        "results": {
            k: {
                "balanced_accuracy": v.get("balanced_accuracy"),
                "accuracy": v.get("accuracy"),
                "f1_macro": v.get("f1_macro"),
                "mcc": v.get("mcc"),
            }
            for k, v in summary.items()
            if isinstance(v, dict) and "balanced_accuracy" in v
        },
        "n_samples": summary.get("n_samples"),
        "n_features": summary.get("n_features"),
        "n_subjects": summary.get("n_subjects"),
    }
    return jsonify(payload)


@app.route("/api/participants")
def api_participants():
    return jsonify({"participants": analytics.participants()})


@app.route("/api/global-stats")
def api_global_stats():
    return jsonify(analytics.global_stats())


@app.route("/api/signal")
def api_signal():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    essai = int(request.args.get("essai", 1))
    return jsonify(analytics.signal_payload(pid, cls, essai))


@app.route("/api/spectrogram")
def api_spectrogram():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    essai = int(request.args.get("essai", 1))
    return jsonify(analytics.spectrogram_payload(pid, cls, essai))


@app.route("/api/bands")
def api_bands():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    return jsonify(analytics.bands_payload(pid, cls))


@app.route("/api/bands-timeline")
def api_bands_timeline():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    essai = int(request.args.get("essai", 1))
    return jsonify(analytics.bands_timeline_payload(pid, cls, essai))


@app.route("/api/indicators")
def api_indicators():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    return jsonify(analytics.indicators_payload(pid, cls))


@app.route("/api/predict-file", methods=["POST"])
def api_predict_file():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Aucun fichier envoyé"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".xlsx"):
        return jsonify({"ok": False, "error": "Le fichier doit être un .xlsx"}), 400
    model_file = request.form.get("model", "best_model")
    tmp = Path(tempfile.gettempdir()) / f"upload_{f.filename}"
    f.save(tmp)
    try:
        res = analytics.predict_path(tmp, model_file)
        return jsonify(res)
    except Exception as exc:  # pragma: no cover
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@app.route("/api/predict-participant")
def api_predict_participant():
    pid = request.args.get("participant", "P01")
    cls = request.args.get("classe", "Repos_calme")
    model_file = request.args.get("model", "best_model")
    try:
        rec = analytics._load(pid, cls)
        res = analytics.predict(rec, model_file)
        res["file"] = f"{pid}_{cls}.xlsx"
        res["classe_reelle"] = cls
        return jsonify(res)
    except Exception as exc:  # pragma: no cover
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/models")
def api_models():
    return jsonify({
        "models": analytics.models_payload(),
        "available": analytics.available_models(),
    })


@app.route("/api/results")
def api_results():
    return jsonify(analytics.results_summary())


# ---------------------------------------------------------------------------
# API temps réel — casque BrainLink Pro en Bluetooth
# ---------------------------------------------------------------------------
REMOTE_LIVE_MESSAGE = (
    "La connexion Bluetooth du casque n'est disponible que sur l'ordinateur "
    "local, pas depuis la version en ligne du site."
)


def _remote_live_snapshot() -> dict:
    """État vide et explicite quand le site tourne sur un serveur distant."""
    return {
        "ok": False,
        "remote": True,
        "status": "disconnected",
        "connected": False,
        "error": REMOTE_LIVE_MESSAGE,
        "device": None,
        "address": None,
        "connected_seconds": None,
        "last_data_age": None,
        "quality": None,
        "quality_label": "Indisponible en ligne",
        "attention": None,
        "meditation": None,
        "battery": None,
        "blink": None,
        "heart_rate": None,
        "packets": 0,
        "invalid_packets": 0,
        "samples": 0,
        "power_packets": 0,
        "fs": 512,
        "raw": [],
        "raw_time": [],
        "raw_stride": 1,
        "power": [],
        "power_time": [],
        "attention_series": {"time": [], "values": []},
        "meditation_series": {"time": [], "values": []},
        "prediction": {"ready": False, "reason": REMOTE_LIVE_MESSAGE},
    }


@app.route("/api/live/scan")
def api_live_scan():
    if REMOTE:
        return jsonify({"ok": False, "devices": [], "status": "disconnected",
                        "remote": True, "error": REMOTE_LIVE_MESSAGE}), 503
    devices = ble_client.scan(8.0)
    snap = ble_client.snapshot()
    resp = jsonify({
        "ok": True,
        "devices": devices,
        "status": snap["status"],
        "error": snap["error"],
    })
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/live/connect", methods=["POST"])
def api_live_connect():
    if REMOTE:
        return jsonify({"ok": False, "remote": True, "error": REMOTE_LIVE_MESSAGE}), 503
    payload = request.get_json(silent=True) or {}
    address = (payload.get("address") or "").strip() or None
    ble_client.start(address=address)
    return jsonify({"ok": True, "status": ble_client.status, "address": address})


@app.route("/api/live/disconnect", methods=["POST"])
def api_live_disconnect():
    if REMOTE:
        return jsonify({"ok": False, "remote": True, "error": REMOTE_LIVE_MESSAGE}), 503
    ble_client.stop()
    return jsonify({"ok": True, "status": ble_client.status})


@app.route("/api/live/state")
def api_live_state():
    if REMOTE:
        resp = jsonify(_remote_live_snapshot())
        resp.headers["Cache-Control"] = "no-store"
        return resp
    model_file = request.args.get("model", "best_model")
    snap = ble_client.snapshot()
    try:
        window = ble_client.window(10.0)
        snap["prediction"] = live_predictor.predict(
            window["power"], window["attention"], window["meditation"], model_file
        )
    except Exception as exc:  # pragma: no cover - diagnostic matériel
        snap["prediction"] = {"ready": False, "reason": f"Prédiction indisponible : {exc}"}
    resp = jsonify(snap)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------------------
# Fichiers statiques générés (figures de résultats)
# ---------------------------------------------------------------------------
@app.route("/results/<path:filename>")
def results_file(filename):
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/models/<path:filename>")
def models_file(filename):
    return send_from_directory(MODELS_DIR, filename, as_attachment=True)


def main():
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if (REMOTE or port != 5000) else "127.0.0.1")
    shown = "127.0.0.1" if host in {"127.0.0.1", "localhost"} else host
    print("=" * 64)
    print("  BrainLink Pro — Tableau de bord EEG")
    print(f"  http://{shown}:{port}" + ("  (mode en ligne, Bluetooth désactivé)" if REMOTE else ""))
    print("=" * 64)
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
