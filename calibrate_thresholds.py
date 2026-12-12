import glob
import json
import os

import numpy as np

from enhanced_recognizer import load_models


MODELS_DIR = "models_enhanced"
DATASET_DIR = "dataset_enhanced"

# Initial percentile.
# This should be recalibrated after collecting the full dataset.
PERCENTILE = 5.0


def calculate_score(model, sequence):
    """
    Calculate normalized adaptive-Viterbi score.
    """

    states, score, weights = model.adaptive_viterbi(
        sequence,
        alpha=0.75
    )

    total_weight = float(np.sum(weights))

    if total_weight <= 0:
        total_weight = 1.0

    return float(score / total_weight)


def main():

    print("=" * 70)
    print("GMM-HMM THRESHOLD CALIBRATION")
    print("=" * 70)

    # load_models() now returns (models, existing_thresholds); we only
    # need the models here since this script is what *creates* the
    # threshold file in the first place.
    models, _existing_thresholds = load_models(MODELS_DIR)

    thresholds = {}

    for letter, model in models.items():

        files = glob.glob(
            f"{DATASET_DIR}/{letter}/*.npy"
        )

        if not files:
            print(
                f"\n{letter}: no samples found"
            )
            continue

        scores = []

        for path in files:

            X = np.load(path).astype(
                np.float64
            )

            score = calculate_score(
                model,
                X
            )

            scores.append(score)

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        threshold = float(
            np.percentile(
                scores,
                PERCENTILE
            )
        )

        thresholds[letter] = threshold

        print()
        print(
            f"{letter}: "
            f"min={scores.min():.4f}, "
            f"mean={scores.mean():.4f}, "
            f"max={scores.max():.4f}"
        )

        print(
            f"    {PERCENTILE:g}th percentile "
            f"threshold = {threshold:.4f}"
        )

    output_path = os.path.join(
        MODELS_DIR,
        "score_thresholds.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            thresholds,
            f,
            indent=2
        )

    print()
    print("=" * 70)
    print(
        f"Saved thresholds to: "
        f"{output_path}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()