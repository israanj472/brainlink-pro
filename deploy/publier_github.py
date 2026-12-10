"""
Publication du projet sur GitHub
================================

Cree (ou reutilise) le depot public `brainlink-pro` du compte connecte, puis
envoie tous les fichiers du projet avec un commit unique.

Utilisation :
    python deploy/publier_github.py

Le jeton est lu dans `deploy/.github_token` (cree par connexion_github.py) ou
dans la variable GITHUB_TOKEN. Il n'est jamais affiche ni publie.

Ensuite Render peut deployer depuis :
    https://github.com/<compte>/brainlink-pro
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = Path(__file__).resolve().parent / ".github_token"
REPO_NAME = "brainlink-pro"

EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache", ".mypy_cache"}
EXCLUDE_PATHS = {
    "deploy/.hf_token",
    "deploy/.github_token",
    "deploy/.render_key",
    "data/Test",
}
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".log", ".tmp")


def read_token() -> str:
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token and TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        sys.exit("Jeton GitHub manquant : lancez d'abord deploy/connexion_github.py")
    return token


def api(method: str, path: str, token: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        "https://api.github.com" + path,
        method=method,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "brainlink-pro-deploy",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = resp.read().decode()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404:
            return None
        raise RuntimeError(f"GitHub {exc.code} sur {path} : {detail}") from None


def collect_files() -> list[Path]:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if rel in EXCLUDE_PATHS or rel.startswith("data/Test/"):
            continue
        if rel.endswith(EXCLUDE_SUFFIXES):
            continue
        if path.name in {".DS_Store", "Thumbs.db"}:
            continue
        files.append(path)
    return files


def main() -> None:
    try:
        from dulwich import porcelain
        from dulwich.repo import Repo
    except ImportError:
        sys.exit("Installez dulwich : python -m pip install dulwich")

    token = read_token()
    user = api("GET", "/user", token)
    login = user["login"]
    print(f"Compte GitHub : {login}")

    repo = api("GET", f"/repos/{login}/{REPO_NAME}", token)
    if repo is None:
        repo = api(
            "POST",
            "/user/repos",
            token,
            {
                "name": REPO_NAME,
                "private": False,
                "description": "Classification EEG Repos calme / Concentration - BrainLink Pro",
                "has_issues": False,
                "has_wiki": False,
                "has_projects": False,
            },
        )
        print(f"Depot cree    : {repo['html_url']}")
    else:
        print(f"Depot existant: {repo['html_url']}")
        if repo.get("size"):
            sys.exit(
                "Ce depot contient deja des fichiers. Renommez-le ou supprimez-le, "
                "puis relancez."
            )

    files = collect_files()
    total = sum(p.stat().st_size for p in files)
    print(f"Fichiers      : {len(files)} ({total / (1024 * 1024):.1f} Mo)")

    work = Path(tempfile.mkdtemp(prefix="brainlink-git-"))
    local = Repo.init(str(work))
    rels = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(f, dest) if hasattr(os, "link") else dest.write_bytes(f.read_bytes())
        rels.append(rel)

    print("Preparation du commit...", flush=True)
    porcelain.add(local, rels)
    email = user.get("email") or f"{login}@users.noreply.github.com"
    signature = f"{login} <{email}>".encode()
    sha = porcelain.commit(
        local,
        message=b"Publication du projet BrainLink Pro",
        author=signature,
        committer=signature,
    )
    src_ref = local.refs.read_ref(b"HEAD").decode()
    if src_ref.startswith("ref: "):
        src_ref = src_ref[5:]
    else:
        src_ref = "HEAD"
    print(f"Commit        : {sha.decode()[:12]}", flush=True)

    url = f"https://{login}:{token}@github.com/{login}/{REPO_NAME}.git"
    print("Envoi vers GitHub (plusieurs minutes possibles)...", flush=True)
    start = time.time()
    porcelain.push(local, url, f"{src_ref}:refs/heads/main")
    print(f"Envoye en {time.time() - start:.0f} s")

    tree = api("GET", f"/repos/{login}/{REPO_NAME}/git/trees/main?recursive=1", token)
    count = len(tree.get("tree", [])) if tree else 0
    print(f"Verification   : {count} entrees sur la branche main")
    print(f"Depot public   : https://github.com/{login}/{REPO_NAME}")


if __name__ == "__main__":
    main()
