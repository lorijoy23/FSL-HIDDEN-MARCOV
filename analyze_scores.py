import glob
import numpy as np

from enhanced_recognizer import load_models


MODELS_DIR = "models_enhanced"
DATASET_DIR = "dataset_enhanced"

models = load_models(MODELS_DIR)

print("=" * 75)
print("VALIDATION SCORE ANALYSIS")
print("=" * 75)

all_scores = {}

for true_letter in sorted(models.keys()):

    files = glob.glob(
        f"{DATASET_DIR}/{true_letter}/*.npy"
    )

    print()
    print("=" * 75)
    print(f"TRUE CLASS: {true_letter}")
    print("=" * 75)

    all_scores[true_letter] = []

    for path in files:

        X = np.load(path).astype(np.float64)

        results = {}

        for model_letter, model in models.items():

            states, score, weights = (
                model.adaptive_viterbi(
                    X,
                    alpha=0.75
                )
            )

            normalized_score = (
                score /
                (np.sum(weights) + 1e-12)
            )

            results[model_letter] = normalized_score

        ranked = sorted(
            results.items(),
            key=lambda x: x[1],
            reverse=True
        )

        best_letter = ranked[0][0]
        best_score = ranked[0][1]

        all_scores[true_letter].append(
            best_score
        )

        print(
            f"{path}: "
            f"Best={best_letter} "
            f"Score={best_score:.4f} "
            f"| "
            + " ".join(
                f"{k}={v:.2f}"
                for k, v in ranked
            )
        )


print()
print("=" * 75)
print("SUMMARY")
print("=" * 75)

for letter, scores in all_scores.items():

    scores = np.asarray(scores)

    print(
        f"{letter}: "
        f"min={scores.min():.4f}, "
        f"max={scores.max():.4f}, "
        f"mean={scores.mean():.4f}, "
        f"std={scores.std():.4f}"
    )