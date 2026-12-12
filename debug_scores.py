import glob
import numpy as np

from enhanced_recognizer import load_models

MODELS_DIR = "models_enhanced"

models = load_models(MODELS_DIR)

print("=" * 70)
print("GMM-HMM SCORE DEBUG")
print("=" * 70)

print("Models:", list(models.keys()))

for letter in ["A", "B", "C"]:

    files = glob.glob(f"dataset_enhanced/{letter}/*.npy")

    if not files:
        print(f"\nNo samples found for {letter}")
        continue

    X = np.load(files[0]).astype(np.float64)

    print()
    print("-" * 70)
    print(f"TEST SAMPLE: {letter}")
    print(f"Shape: {X.shape}")
    print("-" * 70)

    scores = {}

    for model_letter, model in models.items():

        states, score, weights = model.adaptive_viterbi(
            X,
            alpha=0.75
        )

        average_score = score / (np.sum(weights) + 1e-12)

        scores[model_letter] = score

        print(
            f"{model_letter}: "
            f"raw={score:.4f}   "
            f"avg/frame={average_score:.4f}"
        )

    print()
    print("Raw ranking:")

    for letter, score in sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"  {letter}: {score:.4f}")