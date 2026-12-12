"""
train.py
================================================================
Builds the observation codebook (vector quantization) and trains
ONE ORIGINAL/STANDARD DiscreteHMM per FSL letter using Baum-Welch.

This script deliberately does NOT apply:
    - Laplace smoothing during Baum-Welch (see hmm_model.py)
    - any data augmentation to fix class imbalance
    - any outlier / noisy-frame filtering

so that the effects described in the thesis's Statement of the
Problem #2 ("Training FSL data becomes challenging when it contains
... insufficient training samples ... unstable or biased parameter
estimation") can be directly observed in the printed training log
and in models/training_report.json.

Usage:
    python main.py train --states 4 --clusters 48 --iters 30
"""

import os
import json
import numpy as np
from sklearn.cluster import KMeans
import joblib

from utils import Codebook, list_dataset_letters, load_letter_samples
from hmm_model import DiscreteHMM


def build_codebook(dataset_dir="dataset", n_clusters=48, seed=42):
    letters = list_dataset_letters(dataset_dir)
    all_feats = []
    
    for letter in letters:
        for seq in load_letter_samples(letter, dataset_dir):
            # If seq is 2D (num_frames, feature_dim), append its frames directly
            if seq.ndim == 2:
                all_feats.extend(seq)
            elif seq.ndim == 1:
                all_feats.append(seq)

    if not all_feats:
        raise RuntimeError("No training data found in dataset/. Run 'prepare' or 'collect' first.")

    # Validate feature dimensions across all frames
    expected_dim = all_feats[0].shape[-1] if hasattr(all_feats[0], "shape") else len(all_feats[0])
    for idx, feat in enumerate(all_feats):
        dim = feat.shape[-1] if hasattr(feat, "shape") else len(feat)
        if dim != expected_dim:
            raise ValueError(
                f"Feature dimension mismatch at index {idx}: expected {expected_dim}, "
                f"but got {dim}. Ensure all dataset samples were created with identical landmark configurations."
            )

    stacked = np.vstack(all_feats)
    print(f"[train] Fitting K-Means codebook: {stacked.shape[0]} frames, "
          f"{n_clusters} clusters ...")

    n_clusters = min(n_clusters, stacked.shape[0])
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    kmeans.fit(stacked)
    return Codebook(kmeans)


def train_all_letters(dataset_dir="dataset", n_states=4, n_clusters=48,
                       n_iter=30, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)

    codebook = build_codebook(dataset_dir, n_clusters)
    codebook.save(os.path.join(models_dir, "codebook.joblib"))

    letters = list_dataset_letters(dataset_dir)
    report = {"letters": {}, "n_states": n_states, "n_clusters": codebook.n_symbols}

    models = {}
    for letter in letters:
        sequences = load_letter_samples(letter, dataset_dir)
        n_samples = len(sequences)
        if n_samples == 0:
            continue

        symbol_seqs = [codebook.quantize_sequence(seq) for seq in sequences]

        hmm = DiscreteHMM(n_states=n_states, n_symbols=codebook.n_symbols, name=letter)
        ll_log = []
        print(f"\n[train] === Training letter '{letter}' "
              f"({n_samples} sample sequences) ===")
        hmm.baum_welch(symbol_seqs, n_iter=n_iter, log=ll_log)

        zero_B = int(np.sum(hmm.B == 0))
        zero_A = int(np.sum(hmm.A == 0))
        report["letters"][letter] = {
            "n_training_samples": n_samples,
            "final_log_likelihood": ll_log[-1] if ll_log else None,
            "log_likelihood_history": ll_log,
            "zero_probability_emission_cells": zero_B,
            "zero_probability_transition_cells": zero_A,
        }

        models[letter] = hmm.to_dict()

    joblib.dump(models, os.path.join(models_dir, "hmm_models.joblib"))
    with open(os.path.join(models_dir, "training_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n[train] ===================== SUMMARY =====================")
    for letter, info in report["letters"].items():
        flag = "  <-- FEW SAMPLES / UNSTABLE" if info["n_training_samples"] < 5 else ""
        print(f"  {letter}: samples={info['n_training_samples']:>3}  "
              f"final_ll={info['final_log_likelihood']:.2f}  "
              f"zero_emission_cells={info['zero_probability_emission_cells']}{flag}")
    print("[train] Models saved to models/hmm_models.joblib")
    print("[train] Training report saved to models/training_report.json")
    print("        -> Use this report as PROBLEM 2 evidence in the thesis "
          "(unstable/zero-probability parameters from limited or imbalanced data).")

    return models, codebook, report
