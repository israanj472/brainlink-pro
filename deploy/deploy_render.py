"""
Creation automatique du service Render (optionnel)
==================================================

Si vous preferez ne pas cliquer dans l'interface Render, creez une cle API sur
https://dashboard.render.com/u/settings#api-keys puis lancez :

    set RENDER_API_KEY=rnd_xxxxxxxxxxxxxxxxx
    python deploy/deploy_render.py

Le script cree le service web gratuit a partir du depot public Hugging Face,
attend la fin du build et affiche l'URL https://....onrender.com.

Sans cle API, utilisez simplement le lien de deploiement affiche par
`deploy/publier_source.py` (bouton « Deploy » dans le navigateur).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.render.com/v1"
KEY_FILE = Path(__file__).resolve().parent / ".render_key"
DEFAULT_REPO = "https://huggingface.co/datasets/najlaoui/brainlink-pro"


def read_key(cli_key: str | None) -> str:
    key = (cli_key or os.environ.get("RENDER_API_KEY") or "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit(
            "Cle API Render manquante.\n"
            "Creez-en une sur https://dashboard.render.com/u/settings#api-keys\n"
            "puis relancez avec --key rnd_... ou definissez RENDER_API_KEY."
        )
    return key


def call(method: str, path: str, key: str, body: dict | None = None) -> object:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        API + path,
        method=method,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        sys.exit(f"Erreur Render {exc.code} : {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cree le service Render du site BrainLink Pro.")
    parser.add_argument("--key", help="Cle API Render (sinon RENDER_API_KEY ou deploy/.render_key)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="URL Git publique du projet")
    parser.add_argument("--name", default="brainlink-pro", help="Nom du service (defaut : brainlink-pro)")
    parser.add_argument("--plan", default="free", help="Plan Render (defaut : free)")
    args = parser.parse_args()

    key = read_key(args.key)
    owners = call("GET", "/owners?limit=20", key) or []
    if not owners:
        sys.exit("Aucun espace de travail Render trouve pour cette cle.")
    owner_id = owners[0]["owner"]["id"]
    owner_name = owners[0]["owner"].get("name", owner_id)
    print(f"Espace de travail : {owner_name} ({owner_id})")
    print(f"Depot source      : {args.repo}")

    body = {
        "type": "web_service",
        "name": args.name,
        "ownerId": owner_id,
        "repo": args.repo,
        "branch": "main",
        "autoDeployTrigger": "off",
        "envVars": [{"key": "BRAINLINK_REMOTE", "value": "1"}],
        "serviceDetails": {
            "runtime": "docker",
            "plan": args.plan,
            "region": "frankfurt",
            "healthCheckPath": "/healthz",
        },
    }
    created = call("POST", "/services", key, body)
    service = created["service"]
    service_id = service["id"]
    print(f"Service cree      : {service_id}")
    print(f"Tableau de bord   : {service.get('dashboardUrl', '')}")

    status = None
    for _ in range(120):
        deploys = call("GET", f"/services/{service_id}/deploys?limit=1", key) or []
        if deploys:
            status = deploys[0]["deploy"]["status"]
            print(f"  statut : {status}")
            if status in {"live", "build_failed", "canceled", "pre_deploy_failed", "deactivated"}:
                break
        time.sleep(15)

    details = call("GET", f"/services/{service_id}", key) or {}
    url = (details.get("serviceDetails") or {}).get("url", "")
    print()
    if status == "live" and url:
        print(f"Site en ligne : {url}")
    else:
        print(f"Deploiement termine avec le statut : {status}")
        print(f"Suivez les logs sur : {service.get('dashboardUrl', '')}")
        if url:
            print(f"URL prevue : {url}")


if __name__ == "__main__":
    main()
