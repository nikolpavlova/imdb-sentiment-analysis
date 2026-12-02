# Preprocessing: cleaning, tokens, stop words, stemming / lemmatisation, negation tagging
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# download the NLTK data the first time
for res, path in (("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(res, quiet=True)

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.!?,;:]")
HTML_RE = re.compile(r"<[^>]+>")
PUNCT = set(".!?,;:")
NEGATIONS = {"not", "no", "never", "nor", "cannot", "without", "nothing", "none", "neither", "nobody"}

_STOP = set(stopwords.words("english"))
# second stop list that keeps negations (not, no, didn't, ...)
_NEG_STUBS = {"ain", "aren", "couldn", "didn", "doesn", "don", "hadn", "hasn", "haven", "isn", "mightn",
              "mustn", "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn"}
_STOP_KEEP_NEG = {w for w in _STOP if w not in NEGATIONS and not w.endswith("n't") and w not in _NEG_STUBS}

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def _stem(token):
    return _stemmer.stem(token)


@lru_cache(maxsize=200_000)
def _lemma(token):
    # try verb first, then noun (watched -> watch, movies -> movie)
    v = _lemmatizer.lemmatize(token, "v")
    return v if v != token else _lemmatizer.lemmatize(token, "n")


def is_negation(token):
    return token in NEGATIONS or token.endswith("n't")


def tokenize(text):
    text = HTML_RE.sub(" ", text.lower())  # reviews contain <br /> tags
    return TOKEN_RE.findall(text)


def preprocess(text, stop="none", norm="none", negation=False, keep_punct=False):
    """stop: none / all / keep_neg, norm: none / stem / lemma, negation: NOT_ tagging"""
    tokens = tokenize(text)
    if negation:
        # NOT_ prefix until the next punctuation mark
        out, negated = [], False
        for t in tokens:
            if t in PUNCT:
                negated = False
                out.append(t)
            elif is_negation(t):
                negated = True
                out.append(t)
            else:
                out.append("NOT_" + t if negated else t)
        tokens = out

    stop_set = {"all": _STOP, "keep_neg": _STOP_KEEP_NEG}.get(stop, set())
    result = []
    for t in tokens:
        if t in PUNCT:
            if keep_punct:
                result.append(t)
            continue
        prefix, word = ("NOT_", t[4:]) if t.startswith("NOT_") else ("", t)
        if word in stop_set:
            continue
        if norm == "stem":
            word = _stem(word)
        elif norm == "lemma":
            word = _lemma(word)
        result.append(prefix + word)
    return result


def preprocess_corpus(texts, **kwargs):
    return [" ".join(preprocess(t, **kwargs)) for t in texts]


if __name__ == "__main__":
    s = "This movie was NOT good at all.<br /><br />I didn't enjoy the acting, but the songs were great!"
    for cfg in [dict(), dict(stop="all"), dict(stop="keep_neg"), dict(norm="stem"),
                dict(norm="lemma"), dict(negation=True)]:
        print(cfg, "->", preprocess(s, **cfg))
