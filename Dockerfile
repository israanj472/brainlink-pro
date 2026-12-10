FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    BRAINLINK_REMOTE=1

WORKDIR /app

# libgomp1 est requis par XGBoost sur Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-deploy.txt

COPY . .

EXPOSE 7860

# Un seul worker pour ne charger les modèles qu'une fois ; threads pour les
# requêtes simultanées (graphiques, polling, etc.).
# PORT est fourni par l'hébergeur (Render) ; 7860 par défaut (Hugging Face).
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 8 --timeout 180 --access-logfile - webapp.app:app"]
