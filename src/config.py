
# Configuration du projet EEG
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Chemins des données.
# Priorité : variable d'environnement -> dossier local Windows -> dataset embarqué
# (utile pour le déploiement du site sur un serveur Linux).
_DEFAULT_DATASET = Path(r"C:\Users\USER\Downloads\Dataset_BrainLinkPro (1)\Dataset_BrainLinkPro")
_DEFAULT_TEST = Path(r"C:\Users\USER\Downloads\Test")
_BUNDLED_DATA = PROJECT_ROOT / "data"

DATASET_DIR = Path(os.environ.get("BRAINLINK_DATASET_DIR") or (
    _DEFAULT_DATASET if _DEFAULT_DATASET.exists() else _BUNDLED_DATA / "Dataset_BrainLinkPro"
))
TEST_DIR = Path(os.environ.get("BRAINLINK_TEST_DIR") or (
    _DEFAULT_TEST if _DEFAULT_TEST.exists() else _BUNDLED_DATA / "Test"
))

CLASSES = ["Repos_calme", "Concentration"]
LABEL_MAP = {"Repos_calme": 0, "Concentration": 1}
LABEL_NAMES = {0: "Repos calme", 1: "Concentration"}

FS_RAW = 512  # Hz
N_ESSAIS = 3
DUREE_ESSAI = 10  # secondes

BANDES = ['Delta', 'Theta', 'LowAlpha', 'HighAlpha', 'LowBeta', 'HighBeta', 'LowGamma', 'MidGamma']

# STFT / Log-STFT
STFT_NPERSEG = 256        # fenêtre ~0.5s à 512Hz
STFT_NOVERLAP = 128       # 50% recouvrement
STFT_NFFT = 256
STFT_FMAX = 60.0          # Hz, bande utile EEG

RANDOM_STATE = 42
