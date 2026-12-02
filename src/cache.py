# Saves preprocessed text to disk so it is not recomputed every run
import hashlib
import json
import pickle

from src.config import DATA_DIR
from src.preprocess import preprocess_corpus

CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def cached_preprocess(texts, name, **cfg):
    key = hashlib.md5((name + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:12]
    path = CACHE_DIR / f"{name}_{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = preprocess_corpus(texts, **cfg)
    path.write_bytes(pickle.dumps(out))
    return out
