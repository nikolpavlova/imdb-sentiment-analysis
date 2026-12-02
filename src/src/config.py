# Paths, seeds and experiment settings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMDB_DIR = DATA_DIR / "aclImdb"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"

# Large Movie Review Dataset (Maas et al., 2011)
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
IMDB_MD5 = "7c2ac02c03563afcf9b574c7e56c153a"

SEED = 42
SEEDS = [42, 7, 2024]  # 3 random subsets per training size
VAL_SIZE = 5000        # taken from the 25k training reviews
TRAIN_SIZES = [500, 1000, 2500, 5000, 10000, 20000]

for d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
