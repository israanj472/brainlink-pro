"""
Connexion GitHub securisee (device flow)
========================================

Ouvre une autorisation OAuth sans mot de passe : GitHub affiche un code court a
saisir sur https://github.com/login/device. Le jeton obtenu (droit `public_repo`)
est stocke dans `deploy/.github_token`, qui n'est jamais publie.

Utilisation :
    python deploy/connexion_github.py

Le script affiche le code puis attend l'autorisation (15 minutes maximum).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Application OAuth publique « GitHub CLI » (device flow officiel de GitHub).
CLIENT_ID = "178c6fc778ccc68e1d6a"
SCOPE = "public_repo"
TOKEN_FILE = Path(__file__).resolve().parent / ".github_token"


def post(url: str, data: dict) -> dict:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    if TOKEN_FILE.exists() and TOKEN_FILE.read_text(encoding="utf-8").strip():
        print("Un jeton GitHub existe deja dans deploy/.github_token")
        print("Supprimez ce fichier pour refaire la connexion.")
        return

    start = post(
        "https://github.com/login/device/code",
        {"client_id": CLIENT_ID, "scope": SCOPE},
    )
    code = start["user_code"]
    verify = start.get("verification_uri", "https://github.com/login/device")
    expires = int(start.get("expires_in", 900))
    interval = int(start.get("interval", 5))

    print(f"CODE={code}")
    print(f"URL={verify}")
    print(f"Ce code expire dans {expires // 60} minutes.")
    print("En attente de l'autorisation...", flush=True)

    deadline = time.time() + expires
    while time.time() < deadline:
        time.sleep(interval)
        try:
            result = post(
                "https://github.com/login/oauth/access_token",
                {
                    "client_id": CLIENT_ID,
                    "device_code": start["device_code"],
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )
        except urllib.error.HTTPError as exc:
            print(f"Erreur HTTP {exc.code}", flush=True)
            continue

        error = result.get("error")
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += 5
            continue
        if error:
            sys.exit(f"Autorisation refusee ou expiree : {error}")

        token = result.get("access_token")
        if not token:
            continue
        TOKEN_FILE.write_text(token.strip() + "\n", encoding="utf-8")
        print("CONNEXION_OK", flush=True)

        req = urllib.request.Request(
            "https://api.github.com/user",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            user = json.loads(resp.read().decode())
        print(f"COMPTE={user.get('login')}")
        return

    sys.exit("Delai depasse : relancez le script.")


if __name__ == "__main__":
    main()
