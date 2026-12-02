# Runs the whole project in order (first run downloads the data, BiLSTM parts take the longest)
import subprocess
import sys

STEPS = [
    "experiments/exp1_preprocessing.py",
    "experiments/exp1b_significance.py",
    "experiments/exp2_learning_curve.py",
    "experiments/exp3_cross_domain.py",
    "experiments/exp4_movie_level.py",
    "experiments/exp5_error_analysis.py",
    "experiments/exp6_normalisation_vs_size.py",
    "train_final.py",
    "experiments/make_figures.py",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, "-W", "ignore", step], check=True)
