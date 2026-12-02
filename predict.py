"""Analyse movie reviews and output the overall sentiment towards the movie.

Usage:
    python predict.py reviews.txt            # one review per line
    python predict.py --demo                 # reviews of one movie from the IMDB test set
    python predict.py --text "Great film!"   # a single review

Each review is classified as positive or negative; the overall sentiment towards the
movie is the majority vote over all its reviews (binary output, as the task requires).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib

from src.config import MODEL_DIR
from src.preprocess import preprocess_corpus


def load_model():
    path = MODEL_DIR / "sentiment_svm.joblib"
    if not path.exists():
        sys.exit("No trained model found. Run: python train_final.py")
    return joblib.load(path)


def analyse(reviews, model):
    pipe = model["pipeline"]
    X = preprocess_corpus(reviews, **model["prep"])
    preds, scores = pipe.predict(X), pipe.decision_function(X)
    for review, p, s in zip(reviews, preds, scores):
        print(f"[{'POSITIVE' if p else 'NEGATIVE'} {s:+.2f}] {review[:90]}{'...' if len(review) > 90 else ''}")
    share = preds.mean()
    overall = "POSITIVE" if share >= 0.5 else "NEGATIVE"
    print(f"\n{len(reviews)} reviews | positive: {preds.sum()} ({share:.0%}) | negative: {len(preds) - preds.sum()}")
    print(f"Overall sentiment towards the movie: {overall}")
    return overall, share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="text file with one review per line")
    ap.add_argument("--text", help="classify a single review")
    ap.add_argument("--demo", action="store_true", help="use one movie from the IMDB test split")
    args = ap.parse_args()
    model = load_model()
    if args.text:
        reviews = [args.text]
    elif args.demo:
        from src.data import load_imdb
        _, _, test = load_imdb()
        movie = test.movie_id.value_counts().index[0]
        sub = test[test.movie_id == movie]
        print(f"Movie {movie} (https://www.imdb.com/title/{movie}/) - true positive share: {sub.label.mean():.0%}\n")
        reviews = list(sub.text)
    elif args.file:
        reviews = [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        ap.print_help()
        return
    analyse(reviews, model)


if __name__ == "__main__":
    main()
