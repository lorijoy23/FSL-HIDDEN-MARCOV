"""
prepare_dataset.py
================================================================
Converts a USER-SUPPLIED dataset into the format the rest of this
project expects (dataset/<LETTER>/sample_*.npy - sequences of
normalized MediaPipe hand-landmark feature vectors).

Use this INSTEAD of data_collector.py if you already have your own
FSL A-Z dataset (images or short video clips per letter) and don't
want to record everything again with the webcam.

--------------------------------------------------------------
EXPECTED INPUT FOLDER LAYOUT
--------------------------------------------------------------
Put your raw dataset in a folder (default name: dataset_raw/) with
ONE SUBFOLDER PER LETTER, e.g.:

    dataset_raw/
    ├── A/
    │   ├── img001.jpg
    │   ├── img002.jpg
    │   └── clip001.mp4          <- images and/or videos are both OK
    ├── B/
    │   ├── img001.png
    │   └── ...
    ├── C/
    │   └── ...
    ...
    └── Z/
        └── ...

Supported file types:
    Images : .jpg .jpeg .png .bmp
    Videos : .mp4 .avi .mov .mkv

--------------------------------------------------------------
HOW EACH FILE TYPE IS HANDLED
--------------------------------------------------------------
- VIDEO file  -> every frame is passed through MediaPipe Hands,
                 producing a genuine multi-frame observation
                 sequence (this is the ideal case for an HMM,
                 since HMMs model sequences over time).

- IMAGE file  -> a single static gesture only gives ONE landmark
                 reading. Since the HMM needs sequences of length
                 >= 2 to train on, the single frame is repeated
                 REPEAT_COUNT times with a tiny amount of Gaussian
                 jitter added to imitate natural micro-movement.
                 This is a simplification (clearly documented here,
                 not hidden) required because the original dataset
                 is static; it does NOT fabricate new gesture
                 information, it only lets the standard Baum-Welch/
                 Viterbi code run on static-image datasets too.

Usage:
    python main.py prepare --input dataset_raw --output dataset
"""

import os
import glob

import cv2
import numpy as np

from utils import create_hands_detector, extract_feature

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

REPEAT_COUNT = 15      # how many frames a static image is expanded into
JITTER_STD = 0.01      # small noise added to repeated frames


def _process_image(path, hands):
    frame = cv2.imread(path)
    if frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    feat = extract_feature(result.multi_hand_landmarks[0])

    # Expand the single static reading into a short pseudo-sequence
    # (see module docstring - REQUIRED so the HMM has "time steps"
    # to model, since raw images have none).
    seq = []
    for _ in range(REPEAT_COUNT):
        noisy = feat + np.random.normal(0, JITTER_STD, size=feat.shape).astype(np.float32)
        seq.append(noisy)
    return np.array(seq, dtype=np.float32)


def _process_video(path, hands):
    cap = cv2.VideoCapture(path)
    seq = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            feat = extract_feature(result.multi_hand_landmarks[0])
            seq.append(feat)
    cap.release()
    if len(seq) < 2:
        return None
    return np.array(seq, dtype=np.float32)


def prepare_dataset(input_dir="dataset_raw", output_dir="dataset"):
    if not os.path.isdir(input_dir):
        raise RuntimeError(
            f"Input folder '{input_dir}' not found. Create it and put your "
            f"per-letter subfolders inside (see prepare_dataset.py docstring)."
        )

    letters = sorted(
        d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))
    )
    if not letters:
        raise RuntimeError(f"No letter subfolders found inside '{input_dir}'.")

    hands = create_hands_detector(max_num_hands=1, det_conf=0.5, track_conf=0.5)
    summary = {}

    for letter in letters:
        letter_upper = letter.upper()
        in_folder = os.path.join(input_dir, letter)
        out_folder = os.path.join(output_dir, letter_upper)
        os.makedirs(out_folder, exist_ok=True)

        files = sorted(glob.glob(os.path.join(in_folder, "*")))
        saved = 0
        skipped_no_hand = 0

        for fpath in files:
            ext = os.path.splitext(fpath)[1].lower()
            if ext in IMAGE_EXTS:
                seq = _process_image(fpath, hands)
            elif ext in VIDEO_EXTS:
                seq = _process_video(fpath, hands)
            else:
                continue  # skip unsupported file types silently

            if seq is None:
                skipped_no_hand += 1
                continue

            out_path = os.path.join(out_folder, f"sample_{saved}.npy")
            np.save(out_path, seq)
            saved += 1

        summary[letter_upper] = {"saved": saved, "skipped_no_hand": skipped_no_hand,
                                  "total_files": len(files)}
        flag = "  <-- WARNING: 0 usable samples!" if saved == 0 else ""
        print(f"[prepare] {letter_upper}: {saved} sequences saved, "
              f"{skipped_no_hand} file(s) skipped (no hand detected), "
              f"out of {len(files)} input file(s).{flag}")

    hands.close()

    print("\n[prepare] ===================== SUMMARY =====================")
    empty_letters = [lt for lt, s in summary.items() if s["saved"] == 0]
    low_letters = [lt for lt, s in summary.items() if 0 < s["saved"] < 5]
    if empty_letters:
        print(f"[prepare] Letters with NO usable samples (check images/lighting/"
              f"hand visibility): {empty_letters}")
    if low_letters:
        print(f"[prepare] Letters with FEW samples (<5) - expect Problem 2 "
              f"(unstable parameters) evidence for these: {low_letters}")
    print(f"[prepare] Done. Converted dataset is in '{output_dir}/', "
          f"ready for 'python main.py train'.")
    return summary
