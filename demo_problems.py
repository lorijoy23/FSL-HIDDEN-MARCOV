"""
demo_problems.py
================================================================
Generates concrete, screenshot-able EVIDENCE for the thesis's three
"Statement of the Problem" items, using the trained models and the
collected dataset (no live webcam needed to reproduce the figures).

Usage:
    python main.py demo

Outputs (written to output/):
    problem1_emission_confusion_matrix.png
      -> Heatmap of how similar each pair of letters' emission
         distributions are (cosine similarity of B rows). High
         off-diagonal values = ambiguous / visually similar gestures.

    problem1_ambiguous_pairs.txt
      -> Ranked list of the most confusable letter pairs.

    problem2_training_instability.png
      -> Bar chart of samples-per-letter vs. number of zero-probability
         emission cells after Baum-Welch training (shows that letters
         with FEWER samples end up with MORE unstable/zero parameters).

    problem3_decoding_speed_sensitivity.png
      -> Re-runs Viterbi decoding on each stored training sequence at
         normal speed vs. an artificially SPED-UP version (frame
         skipping, simulating a faster signer) and reports how often
         the decoded state path / recognized letter changes -
         demonstrating the standard Viterbi's sensitivity to gesture
         timing variation.
"""

import os
import json
import itertools

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import Codebook, list_dataset_letters, load_letter_samples
from hmm_model import DiscreteHMM


def _load(models_dir="models"):
    models_raw = joblib.load(f"{models_dir}/hmm_models.joblib")
    models = {letter: DiscreteHMM.from_dict(d) for letter, d in models_raw.items()}
    codebook = Codebook.load(f"{models_dir}/codebook.joblib")
    return models, codebook


def problem1_emission_ambiguity(models, out_dir="output"):
    """
    PROBLEM 1: Emission probability ambiguity.
    Compares each letter's *average* emission distribution (mean over
    hidden states) against every other letter's using cosine similarity.
    Values close to 1.0 mean the two gestures are nearly
    indistinguishable to the HMM's discrete emission model.
    """
    letters = sorted(models.keys())
    n = len(letters)
    avg_B = {lt: models[lt].B.mean(axis=0) for lt in letters}

    sim = np.zeros((n, n))
    for i, li in enumerate(letters):
        for j, lj in enumerate(letters):
            a, b = avg_B[li], avg_B[lj]
            denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            sim[i, j] = float(np.dot(a, b) / denom)

    fig, ax = plt.subplots(figsize=(max(6, n * 0.4), max(5, n * 0.4)))
    im = ax.imshow(sim, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(letters, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(letters, fontsize=7)
    ax.set_title("Problem 1: Emission Probability Similarity Between FSL Letters\n"
                  "(1.0 = identical / fully ambiguous observation model)")
    fig.colorbar(im, ax=ax, label="Cosine similarity of B rows")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "problem1_emission_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # ranked ambiguous pairs (excluding self-pairs)
    pairs = []
    for i, j in itertools.combinations(range(n), 2):
        pairs.append((letters[i], letters[j], sim[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)

    with open(os.path.join(out_dir, "problem1_ambiguous_pairs.txt"), "w") as f:
        f.write("Most confusable FSL letter pairs (standard discrete HMM emissions)\n")
        f.write("=" * 70 + "\n")
        for a, b, s in pairs[:20]:
            f.write(f"{a} <-> {b}   similarity = {s:.4f}\n")

    print("[demo] Problem 1 evidence written: "
          "output/problem1_emission_confusion_matrix.png, "
          "output/problem1_ambiguous_pairs.txt")
    return pairs


def problem2_training_instability(report_path="models/training_report.json",
                                   out_dir="output"):
    """
    PROBLEM 2: Parameter estimation limitations.
    Plots samples-per-letter against zero-probability emission cells
    produced by the un-smoothed Baum-Welch re-estimation.
    """
    if not os.path.exists(report_path):
        print("[demo] No training_report.json found - run 'train' first.")
        return

    with open(report_path) as f:
        report = json.load(f)

    letters = sorted(report["letters"].keys())
    n_samples = [report["letters"][lt]["n_training_samples"] for lt in letters]
    zero_cells = [report["letters"][lt]["zero_probability_emission_cells"] for lt in letters]

    fig, ax1 = plt.subplots(figsize=(max(6, len(letters) * 0.5), 5))
    ax2 = ax1.twinx()

    ax1.bar(letters, n_samples, color="steelblue", alpha=0.7, label="Training samples")
    ax2.plot(letters, zero_cells, color="crimson", marker="o", linewidth=2,
              label="Zero-probability emission cells")

    ax1.set_ylabel("Training samples per letter", color="steelblue")
    ax2.set_ylabel("Zero-probability emission cells (post Baum-Welch)", color="crimson")
    ax1.set_xlabel("FSL Letter")
    ax1.set_title("Problem 2: Fewer/Imbalanced Training Samples "
                   "-> Unstable Parameter Estimation")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "problem2_training_instability.png"), dpi=150)
    plt.close(fig)

    print("[demo] Problem 2 evidence written: "
          "output/problem2_training_instability.png")


def problem3_decoding_speed_sensitivity(models, codebook, dataset_dir="dataset",
                                         out_dir="output"):
    """
    PROBLEM 3: Hidden-state decoding difficulties.
    For every stored training sequence, decode it (a) at normal speed
    and (b) sped up (every 2nd frame dropped, simulating a faster
    signer). Reports how often the top predicted letter or hidden
    state path changes between the two conditions.
    """
    letters = list_dataset_letters(dataset_dir)
    total = 0
    letter_changed = 0
    path_length_changed = 0
    rows = []

    for letter in letters:
        sequences = load_letter_samples(letter, dataset_dir)
        for seq in sequences:
            if len(seq) < 6:
                continue
            symbols_normal = codebook.quantize_sequence(seq)
            symbols_fast = symbols_normal[::2]  # simulate a faster signer

            def best_letter_for(obs_seq):
                scores = {lt: hmm.forward(obs_seq)[2] for lt, hmm in models.items()}
                return max(scores.items(), key=lambda kv: kv[1])[0]

            pred_normal = best_letter_for(symbols_normal)
            pred_fast = best_letter_for(symbols_fast)

            path_n, _ = models[pred_normal].viterbi(symbols_normal)
            path_f, _ = models[pred_fast].viterbi(symbols_fast)

            total += 1
            changed = pred_normal != pred_fast
            letter_changed += int(changed)
            path_length_changed += int(len(set(path_n)) != len(set(path_f)))

            rows.append((letter, pred_normal, pred_fast, changed))

    rate = (letter_changed / total * 100) if total else 0.0
    with open(os.path.join(out_dir, "problem3_decoding_speed_sensitivity.txt"), "w") as f:
        f.write("Problem 3: Standard Viterbi decoding sensitivity to gesture speed\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total sequences tested: {total}\n")
        f.write(f"Recognition changed when sped up: {letter_changed} "
                f"({rate:.1f}%)\n")
        f.write(f"Distinct-state-count changed when sped up: {path_length_changed}\n\n")
        f.write(f"{'True Letter':<12}{'Normal-speed Pred':<20}{'Sped-up Pred':<15}{'Changed?'}\n")
        for letter, pn, pf, changed in rows:
            f.write(f"{letter:<12}{pn:<20}{pf:<15}{'YES' if changed else 'no'}\n")

    # simple bar chart summary
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Unchanged", "Changed"], [total - letter_changed, letter_changed],
           color=["seagreen", "crimson"])
    ax.set_title("Problem 3: Effect of Gesture Speed on\nStandard Viterbi Recognition")
    ax.set_ylabel("Number of test sequences")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "problem3_decoding_speed_sensitivity.png"), dpi=150)
    plt.close(fig)

    print(f"[demo] Problem 3 evidence written: "
          f"output/problem3_decoding_speed_sensitivity.png/.txt "
          f"(recognition changed in {rate:.1f}% of sped-up sequences)")


def run_demo(models_dir="models", dataset_dir="dataset", out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    models, codebook = _load(models_dir)

    print("\n[demo] Generating Problem 1 evidence (emission ambiguity) ...")
    problem1_emission_ambiguity(models, out_dir)

    print("\n[demo] Generating Problem 2 evidence (parameter instability) ...")
    problem2_training_instability(os.path.join(models_dir, "training_report.json"), out_dir)

    print("\n[demo] Generating Problem 3 evidence (decoding difficulty) ...")
    problem3_decoding_speed_sensitivity(models, codebook, dataset_dir, out_dir)

    print(f"\n[demo] All evidence files saved in '{out_dir}/'. "
          f"Use these figures directly in Chapter 1 (Figures 1.1-1.3) or the results section.")
