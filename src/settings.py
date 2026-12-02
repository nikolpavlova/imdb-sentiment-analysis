# Settings picked on the validation set in experiment 1 (so the test set is not used for choosing)
import ast

import pandas as pd

from src.config import RESULTS_DIR

FALLBACK = {"prep": dict(norm="lemma"),
            "params": {"nb": {"alpha": 0.1}, "lr": {"C": 30}, "svm": {"C": 1.0}, "nbsvm": {"alpha": 1.0, "C": 1.0}}}


def chosen():
    try:
        best_cfg = ast.literal_eval((RESULTS_DIR / "exp1_best_preprocessing.txt").read_text().splitlines()[1])
        df = pd.read_csv(RESULTS_DIR / "exp1_preprocessing_encoding_tuning.csv")
    except FileNotFoundError:
        return FALLBACK
    params = {}
    for key, name in (("nb", "Naive Bayes"), ("lr", "Logistic Regression"), ("svm", "Linear SVM")):
        part = df[(df.part == "C") & (df.model == name)]
        k, v = part.loc[part.accuracy.idxmax(), "setting"].split("=")  # e.g. "C=10"
        params[key] = {k: float(v)}
    params["nbsvm"] = {"alpha": 1.0, "C": 1.0}  # values from Wang & Manning (2012, p. 92)
    return {"prep": best_cfg, "params": params}
