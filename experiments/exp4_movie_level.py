# Experiment 4: overall sentiment per movie = majority vote over its reviews
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.cache import cached_preprocess
from src.config import RESULTS_DIR
from src.data import load_imdb
from src.models import make_pipeline
from src.settings import chosen

MIN_REVIEWS = 5


def verdict(share):
    return "positive" if share >= 0.5 else "negative"


def run():
    cfg = chosen()
    train, _, test = load_imdb()
    model = make_pipeline("svm", "tfidf", (1, 2), **cfg["params"]["svm"])
    model.fit(cached_preprocess(train.text, "train", **cfg["prep"]), train.label)
    test = test.assign(pred=model.predict(cached_preprocess(test.text, "test", **cfg["prep"])))

    movies = test.groupby("movie_id").agg(n_reviews=("label", "size"), true_share=("label", "mean"),
                                          pred_share=("pred", "mean"), mean_rating=("rating", "mean"))
    movies = movies[movies.n_reviews >= MIN_REVIEWS].copy()
    # Movies whose true reviews are split exactly 50/50 have no majority and are excluded
    # from the verdict agreement (but kept for the error of the positive share).
    decided = movies[movies.true_share != 0.5]
    agree = (decided.true_share.map(verdict) == decided.pred_share.map(verdict)).mean()
    mae = (movies.pred_share - movies.true_share).abs().mean()
    rho, p = spearmanr(movies.pred_share, movies.mean_rating)

    summary = {"movies_with_min_reviews": len(movies), "min_reviews": MIN_REVIEWS,
               "movies_with_clear_majority": len(decided), "verdict_agreement": agree,
               "mae_positive_share": mae, "spearman_pred_share_vs_mean_rating": rho, "spearman_p": p,
               "median_reviews_per_movie": float(movies.n_reviews.median())}
    pd.Series(summary).to_csv(RESULTS_DIR / "exp4_movie_level_summary.csv", header=["value"])
    movies.sort_values("n_reviews", ascending=False).to_csv(RESULTS_DIR / "exp4_movie_level_per_movie.csv")
    for k, v in summary.items():
        print(f"{k:40s} {v:.4f}" if isinstance(v, float) else f"{k:40s} {v}")

    # Agreement by number of reviews per movie: more reviews -> more reliable verdict?
    bins = pd.cut(decided.n_reviews, [4, 9, 19, 30], labels=["5-9", "10-19", "20-30"])
    by_bin = decided.assign(ok=decided.true_share.map(verdict) == decided.pred_share.map(verdict)) \
        .groupby(bins, observed=True)["ok"].agg(["mean", "size"])
    by_bin.to_csv(RESULTS_DIR / "exp4_agreement_by_review_count.csv")
    print(by_bin)

    # how clear the true majority is (distance from a 50/50 split) vs agreement
    d = decided.assign(margin=(decided.true_share - 0.5).abs(),
                       ok=decided.true_share.map(verdict) == decided.pred_share.map(verdict))
    by_margin = d.groupby(pd.cut(d.margin, [0, 0.15, 0.3, 0.5]), observed=True)["ok"].agg(["mean", "size"])
    by_margin.to_csv(RESULTS_DIR / "exp4_agreement_by_margin.csv")
    close_share = d.groupby(bins, observed=True)["margin"].apply(lambda m: (m <= 0.15).mean())
    close_share.to_csv(RESULTS_DIR / "exp4_close_movies_by_review_count.csv")
    print(by_margin)
    print(close_share)


if __name__ == "__main__":
    run()
