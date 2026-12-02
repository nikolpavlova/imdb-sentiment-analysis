# Classical models: vectorizer + classifier in one scikit-learn pipeline
# NB (Jurafsky & Martin, 2013, pp. 653-654), logistic regression (pp. 193-205), linear SVM (p. 213),
# NBSVM (Wang & Manning, 2012, p. 91)
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import SEED


class NBSVM(BaseEstimator, ClassifierMixin):
    """SVM on Naive Bayes log-count ratios, weights interpolated with beta (Wang & Manning, 2012)"""

    def __init__(self, alpha=1.0, C=1.0, beta=0.25):
        self.alpha, self.C, self.beta = alpha, C, beta

    def fit(self, X, y):
        y = np.asarray(y)
        p = self.alpha + np.asarray(X[y == 1].sum(axis=0)).ravel()
        q = self.alpha + np.asarray(X[y == 0].sum(axis=0)).ravel()
        self.r_ = np.log((p / p.sum()) / (q / q.sum()))
        svm = LinearSVC(C=self.C, random_state=SEED).fit(X.multiply(self.r_).tocsr(), y)
        w = svm.coef_.ravel()
        self.coef_ = ((1 - self.beta) * np.abs(w).mean() + self.beta * w)[None, :]
        self.intercept_ = svm.intercept_
        self.classes_ = svm.classes_
        return self

    def decision_function(self, X):
        return np.asarray(X.multiply(self.r_) @ self.coef_.ravel()).ravel() + self.intercept_[0]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def make_vectorizer(encoding="tfidf", ngram=(1, 2), min_df=2, max_features=None):
    # text is already preprocessed, so just split on spaces
    common = dict(ngram_range=ngram, min_df=min_df, max_features=max_features,
                  token_pattern=None, tokenizer=str.split, lowercase=False)
    if encoding == "bow":
        return CountVectorizer(**common)
    if encoding == "binary":
        return CountVectorizer(binary=True, **common)
    return TfidfVectorizer(sublinear_tf=True, **common)


def make_classifier(name, C=1.0, alpha=1.0):
    if name == "nb":
        return MultinomialNB(alpha=alpha)
    if name == "lr":
        return LogisticRegression(C=C, max_iter=2000, solver="liblinear", random_state=SEED)
    if name == "svm":
        return LinearSVC(C=C, random_state=SEED)
    if name == "nbsvm":
        return NBSVM(alpha=alpha, C=C)
    raise ValueError(name)


def make_pipeline(name, encoding="tfidf", ngram=(1, 2), C=1.0, alpha=1.0, min_df=2):
    if name == "nbsvm":
        encoding = "binary"  # NBSVM uses binary features
    return Pipeline([("vec", make_vectorizer(encoding, ngram, min_df)),
                     ("clf", make_classifier(name, C=C, alpha=alpha))])


MODEL_NAMES = {"nb": "Naive Bayes", "lr": "Logistic Regression", "svm": "Linear SVM",
               "nbsvm": "NBSVM", "bilstm": "BiLSTM"}
