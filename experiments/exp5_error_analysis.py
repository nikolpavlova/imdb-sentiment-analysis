# Experiment 5: top features of the SVM and where it makes mistakes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.cache import cached_preprocess
from src.config import RESULTS_DIR
from src.data import load_imdb
from src.models import make_pipeline
from src.settings import chosen


def run():
    cfg = chosen()
    train, _, test = load_imdb()
    pipe = make_pipeline("svm", "tfidf", (1, 2), **cfg["params"]["svm"])
    pipe.fit(cached_preprocess(train.text, "train", **cfg["prep"]), train.label)
    test_prep = cached_preprocess(test.text, "test", **cfg["prep"])
    test = test.assign(pred=pipe.predict(test_prep), score=pipe.decision_function(test_prep),
                       words=test.text.str.split().str.len())

    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    top = pd.DataFrame({"negative_ngram": names[order[:25]], "negative_weight": clf.coef_[0][order[:25]],
                        "positive_ngram": names[order[::-1][:25]],
                        "positive_weight": clf.coef_[0][order[::-1][:25]]})
    top.round(3).to_csv(RESULTS_DIR / "exp5_top_features.csv", index=False)
    print(top.head(15).round(3).to_string())

    test["error"] = test.pred != test.label
    by_rating = test.groupby("rating")["error"].agg(["mean", "size"]).rename(columns={"mean": "error_rate"})
    by_rating.to_csv(RESULTS_DIR / "exp5_error_by_rating.csv")
    bins = pd.qcut(test.words, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    by_len = test.groupby(bins, observed=True).agg(error_rate=("error", "mean"), size=("error", "size"),
                                                    median_words=("words", "median"))
    by_len.to_csv(RESULTS_DIR / "exp5_error_by_length.csv")
    print(by_rating.round(4).to_string())
    print(by_len.round(4).to_string())

    # Most confident mistakes in each direction (for qualitative inspection).
    fp = test[(test.label == 0) & (test.pred == 1)].nlargest(5, "score")
    fn = test[(test.label == 1) & (test.pred == 0)].nsmallest(5, "score")
    ex = pd.concat([fp.assign(kind="false positive"), fn.assign(kind="false negative")])
    ex[["kind", "file", "rating", "score", "text"]].to_csv(RESULTS_DIR / "exp5_confident_errors.csv", index=False)


if __name__ == "__main__":
    run()
