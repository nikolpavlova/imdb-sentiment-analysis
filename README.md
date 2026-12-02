# Sentiment Analysis on Movie Reviews (IMDB)

NLP system that classifies movie reviews as positive or negative and gives the overall sentiment towards a movie.
Project for CSEBAIPNLP01 – Project: NLP, Task 1.

## Results (official IMDB test set, 25,000 reviews)

| Model | Accuracy | F1 |
|---|---|---|
| Linear SVM, TF-IDF uni+bigrams (final, trained on 25k) | **90.72%** | 0.907 |
| Linear SVM (trained on 20k) | 90.47% | 0.905 |
| Logistic Regression (20k) | 90.35% | 0.903 |
| NBSVM (20k) | 90.14% | 0.904 |
| Multinomial Naive Bayes (20k) | 86.60% | 0.862 |
| BiLSTM (20k) | 85.92% | 0.853 |

Overall sentiment per movie (majority vote, movies with ≥ 5 test reviews): matches the true majority for **96.8%** of 1,589 movies.

All numbers are in `results/`, figures in `results/figures/`.

## Data

- **IMDB Large Movie Review Dataset** (Maas et al., 2011) – downloaded automatically from Stanford on the first run (84 MB, checksum verified). Not stored in this repo.
- **Pang & Lee (2004)** polarity dataset v2.0 and **Pang & Lee (2005)** sentence polarity dataset – loaded through NLTK, used only for the cross-domain test.

## Project structure

```
src/
  config.py        paths, seeds, training sizes
  data.py          download + loading (IMDB with movie ids, Pang & Lee sets)
  preprocess.py    tokens, stop words, stemming, lemmatisation, negation tagging
  cache.py         caches preprocessed text
  models.py        Naive Bayes, Logistic Regression, Linear SVM, NBSVM pipelines
  bilstm.py        BiLSTM in PyTorch
  evaluate.py      metrics
  settings.py      settings chosen on the validation set
experiments/
  exp1_preprocessing.py         preprocessing, encodings, hyperparameters (validation set)
  exp1b_significance.py         McNemar test for the preprocessing differences
  exp2_learning_curve.py        500 -> 20,000 training reviews
  exp3_cross_domain.py          test on Pang & Lee datasets
  exp4_movie_level.py           overall sentiment per movie
  exp5_error_analysis.py        top features and errors
  exp6_normalisation_vs_size.py lemmatisation / stemming vs. training size
  make_figures.py
train_final.py     final model on all 25k training reviews
predict.py         classify reviews + overall sentiment of a movie
run_all.py         runs everything in order
```

## How to run

```bash
pip install -r requirements.txt
python run_all.py                 # all experiments (BiLSTM parts take the longest)
python train_final.py             # only the final model
python predict.py --demo          # reviews of one movie from the test set
python predict.py reviews.txt     # your own reviews, one per line
python predict.py --text "Great film, I loved every minute."
```

Python 3.10+. The BiLSTM uses a GPU automatically if one is available, otherwise CPU.
