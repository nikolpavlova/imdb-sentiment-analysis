# Experiment 6: does lemmatisation / stemming help more with less data? (Lane et al., 2019, p. 62)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.cache import cached_preprocess
from src.config import RESULTS_DIR, SEEDS, TRAIN_SIZES
from src.data import load_imdb, subsample
from src.evaluate import metrics
from src.models import MODEL_NAMES, make_pipeline
from src.settings import chosen

VARIANTS = {"lowercase only": dict(), "lemmatised": dict(norm="lemma"),
            "Porter stemmed": dict(norm="stem")}


def run():
    params = chosen()["params"]
    train, _, test = load_imdb()
    rows = []
    for vname, cfg in VARIANTS.items():
        tr = train.assign(prep=cached_preprocess(train.text, "train", **cfg))
        te = cached_preprocess(test.text, "test", **cfg)
        for n in TRAIN_SIZES:
            for seed in SEEDS:
                sub = subsample(tr, n, seed)
                for m in ("nb", "svm"):
                    pipe = make_pipeline(m, "tfidf", (1, 2), **params[m]).fit(sub.prep, sub.label)
                    acc = metrics(test.label, pipe.predict(te))["accuracy"]
                    rows.append({"variant": vname, "n_train": n, "seed": seed, "model": MODEL_NAMES[m],
                                 "accuracy": acc})
            print(vname, n, "done")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp6_normalisation_vs_size.csv", index=False)
    piv = df.groupby(["model", "n_train", "variant"])["accuracy"].mean().unstack("variant")
    piv["lemma_gain_pp"] = 100 * (piv["lemmatised"] - piv["lowercase only"])
    piv["stem_gain_pp"] = 100 * (piv["Porter stemmed"] - piv["lowercase only"])
    piv.round(4).to_csv(RESULTS_DIR / "exp6_summary.csv")
    print(piv.round(4))


if __name__ == "__main__":
    run()
