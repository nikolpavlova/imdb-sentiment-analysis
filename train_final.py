# Trains the final model (linear SVM) on all 25k training reviews and saves it
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from src.config import MODEL_DIR, RESULTS_DIR
from src.data import load_imdb
from src.evaluate import metrics, save_json
from src.models import make_pipeline
from src.preprocess import preprocess_corpus
from src.settings import chosen


def main():
    cfg = chosen()
    train, val, test = load_imdb()
    full = pd.concat([train, val])  # all official training reviews
    pipe = make_pipeline("svm", "tfidf", (1, 2), **cfg["params"]["svm"])
    pipe.fit(preprocess_corpus(full.text, **cfg["prep"]), full.label)
    res = metrics(test.label, pipe.predict(preprocess_corpus(test.text, **cfg["prep"])))
    print("Final model on the official test split:", {k: round(v, 4) for k, v in res.items()})
    joblib.dump({"pipeline": pipe, "prep": cfg["prep"]}, MODEL_DIR / "sentiment_svm.joblib")
    save_json({"settings": cfg, "test_metrics": res, "n_train": len(full), "n_test": len(test)},
              RESULTS_DIR / "final_model_test_metrics.json")


if __name__ == "__main__":
    main()
