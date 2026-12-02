# Experiment 2: from small to large training sets (500 -> 20k), always tested on the 25k test set
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.cache import cached_preprocess
from src.config import RESULTS_DIR, SEEDS, TRAIN_SIZES
from src.data import load_imdb, subsample
from src.evaluate import metrics
from src.models import MODEL_NAMES, make_pipeline
from src.settings import chosen


def run(include_bilstm=True):
    cfg = chosen()
    print("Settings:", cfg)
    train, val, test = load_imdb()
    train = train.assign(prep=cached_preprocess(train.text, "train", **cfg["prep"]))
    val_prep = cached_preprocess(val.text, "val", **cfg["prep"])
    test_prep = cached_preprocess(test.text, "test", **cfg["prep"])
    rows = []
    out = RESULTS_DIR / "exp2_learning_curve.csv"

    for n in TRAIN_SIZES:
        for seed in SEEDS:
            sub = subsample(train, n, seed)
            for m in ("nb", "lr", "svm", "nbsvm"):
                pipe = make_pipeline(m, "tfidf", (1, 2), **cfg["params"][m])
                t0 = time.time()
                pipe.fit(sub.prep, sub.label)
                fit_s = time.time() - t0
                res = metrics(test.label, pipe.predict(test_prep))
                rows.append({"n_train": n, "seed": seed, "model": MODEL_NAMES[m], "fit_s": fit_s, **res})
                print(f"n={n:<6} seed={seed:<5} {MODEL_NAMES[m]:20s} acc={res['accuracy']:.4f} f1={res['f1']:.4f}")
        pd.DataFrame(rows).to_csv(out, index=False)

    if include_bilstm:
        from src.bilstm import BiLSTMSentiment
        for n in TRAIN_SIZES:
            sub = subsample(train, n, SEEDS[0])
            # Keep the number of gradient updates reasonable for small sets.
            epochs = 8 if n <= 2500 else 5
            model = BiLSTMSentiment(epochs=epochs, seed=SEEDS[0])
            t0 = time.time()
            print(f"BiLSTM n={n}")
            model.fit(list(sub.prep), sub.label.values, list(val_prep), val.label.values)
            fit_s = time.time() - t0
            res = metrics(test.label, model.predict(list(test_prep)))
            best_epoch = max(model.history, key=lambda h: h["val_accuracy"])["epoch"]
            rows.append({"n_train": n, "seed": SEEDS[0], "model": MODEL_NAMES["bilstm"], "fit_s": fit_s,
                         "best_epoch": best_epoch, **res})
            print(f"n={n:<6} BiLSTM acc={res['accuracy']:.4f} f1={res['f1']:.4f} ({fit_s:.0f}s)")
            pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summary = df.groupby(["model", "n_train"])["accuracy"].agg(["mean", "std"]).round(4)
    summary.to_csv(RESULTS_DIR / "exp2_learning_curve_summary.csv")
    print(summary)


if __name__ == "__main__":
    run(include_bilstm="--no-bilstm" not in sys.argv)
