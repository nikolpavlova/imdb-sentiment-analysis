# Experiment 1: preprocessing steps, encodings and hyperparameters (train 20k, validation 5k)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.cache import cached_preprocess
from src.config import RESULTS_DIR
from src.data import load_imdb
from src.evaluate import metrics
from src.models import MODEL_NAMES, make_pipeline

PREPROCESSING = {
    "P0 lowercase only": dict(),
    "P1 stop words removed (full list)": dict(stop="all"),
    "P2 stop words removed (negations kept)": dict(stop="keep_neg"),
    "P3 Porter stemming": dict(norm="stem"),
    "P4 WordNet lemmatisation": dict(norm="lemma"),
    "P5 negation tagging": dict(negation=True),
    "P6 P2 + lemmatisation": dict(stop="keep_neg", norm="lemma"),
    "P7 P2 + lemmatisation + negation tagging": dict(stop="keep_neg", norm="lemma", negation=True),
}
ENCODINGS = {
    "BoW counts, unigrams": ("bow", (1, 1)),
    "BoW counts, uni+bigrams": ("bow", (1, 2)),
    "Binary, uni+bigrams": ("binary", (1, 2)),
    "TF-IDF, unigrams": ("tfidf", (1, 1)),
    "TF-IDF, uni+bigrams": ("tfidf", (1, 2)),
}
MODELS = ["nb", "lr", "svm"]


def run():
    train, val, _ = load_imdb()
    rows = []

    # Part A: preprocessing
    for pname, cfg in PREPROCESSING.items():
        t0 = time.time()
        Xtr = cached_preprocess(train.text, "train", **cfg)
        Xva = cached_preprocess(val.text, "val", **cfg)
        prep_time = time.time() - t0
        vocab = len({w for doc in Xtr for w in doc.split()})
        for m in MODELS:
            pipe = make_pipeline(m, "tfidf", (1, 2))
            t0 = time.time()
            pipe.fit(Xtr, train.label)
            res = metrics(val.label, pipe.predict(Xva))
            rows.append({"part": "A", "setting": pname, "model": MODEL_NAMES[m], "vocab": vocab,
                         "prep_s": round(prep_time, 1), "fit_s": round(time.time() - t0, 1), **res})
            print(f"A | {pname:45s} | {MODEL_NAMES[m]:20s} | acc={res['accuracy']:.4f}")

    dfA = pd.DataFrame(rows)
    best_name = dfA.groupby("setting")["accuracy"].mean().idxmax()
    best_cfg = PREPROCESSING[best_name]
    print("Best preprocessing (mean accuracy over the three models):", best_name)

    # Part B: encodings
    Xtr = cached_preprocess(train.text, "train", **best_cfg)
    Xva = cached_preprocess(val.text, "val", **best_cfg)
    for ename, (enc, ngram) in ENCODINGS.items():
        for m in MODELS:
            pipe = make_pipeline(m, enc, ngram)
            pipe.fit(Xtr, train.label)
            res = metrics(val.label, pipe.predict(Xva))
            n_feat = len(pipe.named_steps["vec"].vocabulary_)
            rows.append({"part": "B", "setting": ename, "model": MODEL_NAMES[m], "vocab": n_feat, **res})
            print(f"B | {ename:45s} | {MODEL_NAMES[m]:20s} | acc={res['accuracy']:.4f} | features={n_feat}")

    # Part C: hyperparameters (TF-IDF uni+bigrams, best preprocessing)
    grid = {"nb": [("alpha", a) for a in (0.01, 0.03, 0.1, 0.3, 1.0)],
            "lr": [("C", c) for c in (1, 3, 10, 30, 100)],
            "svm": [("C", c) for c in (0.1, 0.3, 1, 3, 10)]}
    for m, params in grid.items():
        for key, value in params:
            pipe = make_pipeline(m, "tfidf", (1, 2), **{key: value})
            pipe.fit(Xtr, train.label)
            res = metrics(val.label, pipe.predict(Xva))
            rows.append({"part": "C", "setting": f"{key}={value}", "model": MODEL_NAMES[m], **res})
            print(f"C | {key}={value:<8} | {MODEL_NAMES[m]:20s} | acc={res['accuracy']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1_preprocessing_encoding_tuning.csv", index=False)
    (RESULTS_DIR / "exp1_best_preprocessing.txt").write_text(best_name + "\n" + repr(best_cfg) + "\n")
    print(df.pivot_table(index=["part", "setting"], columns="model", values="accuracy").round(4))


if __name__ == "__main__":
    run()
