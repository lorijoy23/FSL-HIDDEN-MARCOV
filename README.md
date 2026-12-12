# Original HMM – Filipino Sign Language (FSL) Recognition Simulation

A Python + MediaPipe simulation that uses **only the standard/original
Hidden Markov Model** (no GMM, no smoothing, no adaptive decoding) to
recognize FSL alphabet gestures (A–Z) and build them into simple Filipino
words — built specifically to **surface the limitations** described in the
thesis's Statement of the Problem, not to fix them.

collect,prepare,train,run,demo,enhanced-collect,enhanced-prepare,enhanced-train,enhanced-run

## Project structure

```
fsl_hmm_sim/
├── main.py             # CLI entry point (collect / train / run / demo)
├── hmm_model.py         # ORIGINAL HMM: Forward, Baum-Welch, Viterbi (no enhancements)
├── utils.py              # MediaPipe hand tracking, feature extraction, codebook (VQ)
├── data_collector.py     # Webcam tool to record per-letter training sequences
├── prepare_dataset.py     # Converts YOUR OWN image/video dataset into the required format
├── train.py               # Builds codebook + trains one HMM per letter
├── recognizer.py          # Real-time recognition + word building + HUD overlay
├── demo_problems.py       # Generates offline evidence figures for Problems 1-3
├── requirements.txt
├── dataset/                # Recorded landmark sequences: dataset/<LETTER>/sample_*.npy
├── models/                 # Trained HMMs + codebook + training_report.json
└── output/                 # Generated evidence plots/reports (for the thesis)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

```

Requires a working webcam and Python 3.8+ (per the thesis's own system
requirements in Chapter 3).

## 1. Collect training data

Run once per letter (repeat A–Z). You can and should collect an
**imbalanced** number of samples on purpose (e.g. 3 for "M", 15 for "L")
to reproduce the thesis's Problem 2 scenario:

```bash
python main.py collect --letter A --samples 15 --frames 20
python main.py collect --letter M --samples 3  --frames 20


 #enhanced version 
python main.py enhanced-run #to run the program
python main.py enhanced-collect --letter Z --samples 20 --frames 30 --dataset-dir dataset_enhanced #to collect new sample
python main.py enhanced-train #training of new sample
python main.py enhanced-prepare --input dataset_raw --output dataset_enhanced #convert dataset image/video
python main.py calibrate | python calibrate_thresholds.py #omputes per-letter rejection thresholds from validation data

python main.py enhanced-collect --letter A --samples 30 --frames 30 --dataset-dir dataset
aa

python main.py compare --cam 0 --original-models-dir models --enhanced-models-dir models_28_validation  #to run the both existing and enhanced
python main.py compare --cam 0 --original-models-dir models --enhanced-models-dir models_enhanced


...
```

Controls: `SPACE` start/stop recording a sample, `Q` quit.

## 1b. (Alternative) Use your OWN existing dataset instead

If you already have an FSL A-Z dataset, skip `collect` entirely:

1. Arrange your files like this:
   ```
   dataset_raw/
   ├── A/  (images and/or short video clips of letter A)
   ├── B/
   ├── C/
   ...
   └── Z/
   ```
2. Convert it into the format the HMM needs:
   ```bash
   python main.py prepare --input dataset_raw --output dataset
   ```
   - Videos are read frame-by-frame through MediaPipe (ideal, since HMMs
     model sequences over time).
   - Static images are expanded into a short repeated pseudo-sequence
     (documented in `prepare_dataset.py`) so Baum-Welch has frames to
     train on — this is a simplification for static datasets, not a
     smoothing/enhancement trick.
3. The script prints how many samples were saved per letter and flags
   any letter with 0 or very few (<5) usable samples — keep this printout,
   it's useful evidence for Problem 2.

## 2. Train the original HMM

```bash
python main.py train --states 4 --clusters 48 --iters 30
```

This:
- builds a single K-Means codebook (vector quantization) shared by all
  letters — the discrete observation vocabulary `V` required by the
  original HMM's Step 4,
- trains **one independent standard HMM per letter** with **un-smoothed**
  Baum-Welch (`hmm_model.py`), printing the log-likelihood and the number
  of zero-probability parameter cells at every iteration,
- saves `models/hmm_models.joblib`, `models/codebook.joblib`, and
  `models/training_report.json`.

## 3. Run real-time recognition

```bash
python main.py run
```

Displays live: detected letter, current word, current hidden state
(from Viterbi), emission probability of the current observation,
transition probability row, recognition confidence, and the **top-3
candidate letters** — the last one directly shows Problem 1 (ambiguity)
whenever two letters score nearly the same.

Controls: `SPACE` add a space, `BACKSPACE` delete last letter, `C` clear
word, `Q` quit.

## 4. Generate thesis evidence (no webcam needed)

```bash
python main.py demo
```

Produces, in `output/`:

| File | Demonstrates |
|---|---|
| `problem1_emission_confusion_matrix.png` | **Problem 1** – heatmap of how similar (confusable) each letter's discrete emission distribution is to every other letter's |
| `problem1_ambiguous_pairs.txt` | **Problem 1** – ranked list of most confusable letter pairs |
| `problem2_training_instability.png` | **Problem 2** – samples-per-letter vs. zero-probability parameter cells after un-smoothed Baum-Welch |
| `problem3_decoding_speed_sensitivity.png` / `.txt` | **Problem 3** – how often standard Viterbi's decoded letter/hidden-state path changes when the same gesture is sped up (frame-skipped) to simulate a faster signer |

These map directly onto Figures 1.1–1.3 in Chapter 1 of the thesis.

## Where the "original algorithm" lives

Every formula from the thesis's "Existing Algorithm" (Steps 1–7) is
implemented, unmodified, in `hmm_model.py`, with inline comments marking
exactly which lines correspond to which thesis step and which problem
they expose. No Gaussian Mixture Model, Laplace smoothing, temporal frame
weighting, or post-decoding confidence smoothing is present anywhere in
this codebase — those are the thesis's *proposed enhancements*, and this
simulation exists to justify why they're needed.
