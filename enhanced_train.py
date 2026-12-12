"""Training entry point for the proposed Enhanced GMM-HMM."""

import os
import json
import numpy as np
import joblib

from utils import list_dataset_letters, load_letter_samples
from enhanced_hmm import GMMHMM


def train_all_letters(dataset_dir="dataset_enhanced", n_states=5,
                      n_mixtures=3, n_iter=20, models_dir="models_enhanced",
                      laplace_epsilon=1e-3, covariance_floor=1e-4):
    os.makedirs(models_dir, exist_ok=True)
    letters = list_dataset_letters(dataset_dir)
    if not letters:
        raise RuntimeError(f"No training data found in '{dataset_dir}'.")

    models = {}
    report = {
        "algorithm": "Enhanced GMM-HMM",
        "n_states": n_states,
        "n_mixtures": n_mixtures,
        "laplace_epsilon": laplace_epsilon,
        "covariance_floor": covariance_floor,
        "letters": {},
    }

    for letter in letters:
        sequences = load_letter_samples(letter, dataset_dir)
        sequences = [np.asarray(s, dtype=np.float64) for s in sequences
                     if np.asarray(s).ndim == 2 and len(s) >= 2]
        if not sequences:
            continue

        feature_dim = sequences[0].shape[1]
        hmm = GMMHMM(
            n_states=n_states,
            n_mixtures=n_mixtures,
            feature_dim=feature_dim,
            name=letter,
            laplace_epsilon=laplace_epsilon,
            covariance_floor=covariance_floor,
        )
        print(f"\n[enhanced-train] === Training '{letter}' "
              f"({len(sequences)} sequences, D={feature_dim}) ===")
        history = hmm.baum_welch(sequences, n_iter=n_iter)
        models[letter] = hmm.to_dict()
        report["letters"][letter] = {
            "n_training_samples": len(sequences),
            "feature_dim": feature_dim,
            "iterations_completed": len(history),
            "final_log_likelihood": history[-1] if history else None,
            "log_likelihood_history": history,
        }

    joblib.dump(models, os.path.join(models_dir, "gmm_hmm_models.joblib"))
    with open(os.path.join(models_dir, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[enhanced-train] Saved models to {models_dir}/gmm_hmm_models.joblib")
    return models, report