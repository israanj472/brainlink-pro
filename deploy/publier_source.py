"""
Publication du code source et deploiement du site BrainLink Pro
================================================================

Le site est une application Flask : il a besoin d'un vrai serveur Python.
Hugging Face Spaces ne propose plus de Space Docker gratuit (il faut un abonnement
PRO depuis 2026), mais Render heberge gratuitement un service web Docker, sans
carte bancaire.

Ce script publie le projet dans un depot **dataset public** Hugging Face (gratuit),
qui sert de source Git publique a Render. Render construit ensuite l'image avec le
`Dockerfile` du projet et l'URL devient :

    https://brainlink-pro.onrender.com

Prerequis :
  1. Un compte Hugging Face (deja cree) et un jeton d'ecriture
     https://huggingface.co/settings/tokens
  2. Un compte Render gratuit (e-mail, sans carte bancaire)
     https://dashboard.render.com/register

Utilisation :

    python deploy/publier_source.py
    python deploy/publier_source.py --token hf_xxxxxxxxxxxxxxxxx

ou, sans ecrire le jeton dans la commande :

    set HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
    python deploy/publier_source.py

Ensuite, ouvrir le lien Render affiche a la fin, se connecter, verifier le plan
« Free » puis cliquer sur « Deploy ». Le premier build prend quelques minutes.

Attention : le depot public rend le code, les modeles et le dataset
telechargeables par toute personne ayant le lien.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = Path(__file__).resolve().parent / ".hf_token"
REPO_NAME = "brainlink-pro"

IGNORE = [
    ".git/*",
    ".gitignore",
    "**/__pycache__/*",
    "**/*.pyc",
    "**/*.pyo",
    "*.log",
    "**/*.log",
    ".venv/*",
    "venv/*",
    "deploy/.hf_token",
    "deploy/.gitignore",
    "webapp_out.log",
    "webapp_err.log",
]


def read_token(cli_token: str | None) -> str:
    token = (cli_token or os.environ.get("HF_TOKEN") or "").strip()
    if not token and TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        sys.exit(
            "Jeton Hugging Face manquant.\n"
            "Creez-en un sur https://huggingface.co/settings/tokens (droits Write),\n"
            "puis relancez avec --token hf_... ou definissez HF_TOKEN."
        )
    return token


def human_size(path: Path) -> str:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return f"{total / (1024 * 1024):.1f} Mo"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publie le projet sur Hugging Face (source Git) pour Render."
    )
    parser.add_argument("--token", help="Jeton Hugging Face (sinon HF_TOKEN ou deploy/.hf_token)")
    parser.add_argument("--repo", default=REPO_NAME, help=f"Nom du depot (defaut : {REPO_NAME})")
    parser.add_argument("--private", action="store_true", help="Depot prive (Render ne pourra pas le cloner)")
    parser.add_argument("--dry-run", action="store_true", help="Afficher seulement la liste des fichiers")
    args = parser.parse_args()

    print(f"Projet : {ROOT}")
    print(f"Taille : {human_size(ROOT)}")

    if args.dry_run:
        skipped = {".git", "__pycache__", ".venv", "venv"}
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            if any(part in skipped for part in path.parts):
                continue
            if path.name.endswith((".pyc", ".pyo", ".log")):
                continue
            if path.name == ".hf_token":
                continue
            print("  ", path.relative_to(ROOT))
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        sys.exit("Installez d'abord huggingface_hub : python -m pip install huggingface_hub")

    token = read_token(args.token)
    api = HfApi(token=token)
    who = api.whoami()
    username = who.get("name") or who.get("user")
    repo_id = f"{username}/{args.repo}"
    print(f"Compte : {username}")
    print(f"Depot  : https://huggingface.co/datasets/{repo_id}")

    create_repo(
        repo_id=repo_id,
        token=token,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )

    print("Envoi des fichiers (peut prendre plusieurs minutes)…")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(ROOT),
        ignore_patterns=IGNORE,
        commit_message="Publication du projet BrainLink Pro",
    )

    repo_url = f"https://huggingface.co/datasets/{repo_id}"
    deploy_url = f"https://render.com/deploy?repo={repo_url}"
    print("\nSource publiee.")
    print(f"Depot public : {repo_url}")
    print("\nPour mettre le site en ligne :")
    print("  1. Creer un compte Render gratuit : https://dashboard.render.com/register")
    print("  2. Ouvrir ce lien et cliquer sur « Deploy » :")
    print(f"     {deploy_url}")
    print("  3. Verifier : Name = brainlink-pro, Region = Frankfurt, Plan = Free,")
    print("     Runtime = Docker, Health Check Path = /healthz")
    print("  4. Attendre la fin du build (quelques minutes).")
    print("\nURL du site une fois deploye : https://brainlink-pro.onrender.com")


if __name__ == "__main__":
    main()
