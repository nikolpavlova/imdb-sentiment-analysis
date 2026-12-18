# Data collection: IMDB reviews (Maas et al., 2011) + two Pang & Lee datasets for the cross-dataset test
import hashlib
import re
import tarfile
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, IMDB_DIR, IMDB_MD5, IMDB_URL, SEED, VAL_SIZE


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_imdb():
    if (IMDB_DIR / "train").exists():
        return
    archive = DATA_DIR / "aclImdb_v1.tar.gz"
    if not archive.exists():
        print(f"Downloading {IMDB_URL} (84 MB) ...")
        urllib.request.urlretrieve(IMDB_URL, archive)
    if _md5(archive) != IMDB_MD5:
        raise RuntimeError("Checksum mismatch, not the official archive.")
    print("Extracting ...")
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(DATA_DIR, filter="data")
        except TypeError:  # older Python without the filter argument
            tar.extractall(DATA_DIR)


def _movie_id(url):
    m = re.search(r"tt\d+", url)
    return m.group(0) if m else url.strip()


def _load_split(split):
    rows = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        folder = IMDB_DIR / split / label_name
        # line i of urls_*.txt is the movie of review i
        urls = (IMDB_DIR / split / f"urls_{label_name}.txt").read_text(encoding="utf-8").splitlines()
        for file in folder.glob("*.txt"):
            review_id, rating = map(int, file.stem.split("_"))  # file name: id_rating.txt
            rows.append({"text": file.read_text(encoding="utf-8"), "label": label, "rating": rating,
                         "movie_id": _movie_id(urls[review_id]), "file": f"{split}/{label_name}/{file.name}"})
    return pd.DataFrame(rows).sort_values("file").reset_index(drop=True)


def load_imdb():
    """train (20k), validation (5k, from the official train split) and test (25k)"""
    download_imdb()
    train_full = _load_split("train")
    test = _load_split("test")
    train, val = train_test_split(train_full, test_size=VAL_SIZE, stratify=train_full["label"],
                                  random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test


def subsample(df, n, seed):
    # balanced subset: n/2 positive, n/2 negative
    parts = [g.sample(n // 2, random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _ensure_nltk(resource, path):
    import nltk
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


def load_pang_lee_documents():
    # polarity dataset v2.0, 2,000 full reviews (Pang & Lee, 2004)
    _ensure_nltk("movie_reviews", "corpora/movie_reviews")
    from nltk.corpus import movie_reviews as mr
    rows = [{"text": mr.raw(fid), "label": int(cat == "pos")}
            for cat in mr.categories() for fid in mr.fileids(cat)]
    return pd.DataFrame(rows)


def load_pang_lee_sentences():
    # sentence polarity dataset v1.0, 10,662 snippets (Pang & Lee, 2005)
    _ensure_nltk("sentence_polarity", "corpora/sentence_polarity")
    from nltk.corpus import sentence_polarity as sp
    rows = [{"text": " ".join(sent), "label": int(cat == "pos")}
            for cat in sp.categories() for sent in sp.sents(categories=cat)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tr, va, te = load_imdb()
    print(len(tr), len(va), len(te), "| test movies:", te.movie_id.nunique())
    # maas et al. say train and test have different movies, check it
    train_full = pd.concat([tr, va])
    common = set(train_full.movie_id) & set(te.movie_id)
    print("movies in train and test:", len(common))
    for m in common:
        print(m, (train_full.movie_id == m).sum(), "train /", (te.movie_id == m).sum(), "test")
    # how many reviews fit into the 300 tokens of the bilstm
    lengths = tr.text.str.split().str.len()
    print("mean length:", round(lengths.mean(), 1), "| median:", lengths.median())
    print("share <= 300 words:", round((lengths <= 300).mean(), 3))