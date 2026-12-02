# Experiment 1b: McNemar test, is each preprocessing setting really different from lowercase only?
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from experiments.exp1_preprocessing import PREPROCESSING
from src.cache import cached_preprocess
from src.config import RESULTS_DIR
from src.data import load_imdb
from src.models import make_pipeline


def mcnemar(y, a, b):
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def run():
    train, val, _ = load_imdb()
    y = val.label.values
    preds = {}
    for name, cfg in PREPROCESSING.items():
        pipe = make_pipeline("svm", "tfidf", (1, 2))
        pipe.fit(cached_preprocess(train.text, "train", **cfg), train.label)
        preds[name] = pipe.predict(cached_preprocess(val.text, "val", **cfg))
    base = preds["P0 lowercase only"]
    rows = []
    for name, p in preds.items():
        n01, n10, pval = mcnemar(y, base, p)
        rows.append({"setting": name, "accuracy": (p == y).mean(), "only_P0_correct": n01,
                     "only_setting_correct": n10, "p_value": pval})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1b_mcnemar_svm.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    run()
