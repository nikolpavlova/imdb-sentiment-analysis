# Experiment 3: models trained on IMDB, tested on two other movie review datasets (Pang & Lee)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.cache import cached_preprocess
from src.config import RESULTS_DIR, SEED
from src.data import load_imdb, load_pang_lee_documents, load_pang_lee_sentences
from src.evaluate import metrics
from src.models import MODEL_NAMES, make_pipeline
from src.settings import chosen


def run(include_bilstm=True):
    cfg = chosen()
    train, val, test = load_imdb()
    Xtr = cached_preprocess(train.text, "train", **cfg["prep"])
    targets = {
        "IMDB test (in-domain, 25,000 reviews)": (test, cached_preprocess(test.text, "test", **cfg["prep"])),
    }
    docs, sents = load_pang_lee_documents(), load_pang_lee_sentences()
    targets["Pang & Lee 2004 documents (2,000)"] = (docs, cached_preprocess(docs.text, "pl_docs", **cfg["prep"]))
    targets["Pang & Lee 2005 sentences (10,662)"] = (sents, cached_preprocess(sents.text, "pl_sents", **cfg["prep"]))

    models = {}
    for m in ("nb", "lr", "svm", "nbsvm"):
        models[MODEL_NAMES[m]] = make_pipeline(m, "tfidf", (1, 2), **cfg["params"][m]).fit(Xtr, train.label)
    if include_bilstm:
        from src.bilstm import BiLSTMSentiment
        val_prep = cached_preprocess(val.text, "val", **cfg["prep"])
        models["BiLSTM"] = BiLSTMSentiment(epochs=5, seed=SEED).fit(list(Xtr), train.label.values,
                                                                     list(val_prep), val.label.values)

    rows = []
    for tname, (df, X) in targets.items():
        lengths = df.text.str.split().str.len()
        for mname, model in models.items():
            pred = model.predict(list(X) if mname == "BiLSTM" else X)
            res = metrics(df.label, pred)
            rows.append({"target": tname, "model": mname, "mean_words": round(lengths.mean(), 1), **res})
            print(f"{tname:42s} {mname:20s} acc={res['accuracy']:.4f} f1={res['f1']:.4f}")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "exp3_cross_domain.csv", index=False)
    print(out.pivot_table(index="target", columns="model", values="accuracy").round(4))


if __name__ == "__main__":
    run(include_bilstm="--no-bilstm" not in sys.argv)
