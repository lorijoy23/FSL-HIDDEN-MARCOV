"""
data_collector.py
================================================================
Records short webcam clips of a single FSL letter being signed and
saves the per-frame normalized hand-landmark feature vectors as a
.npy sequence under dataset/<LETTER>/sample_<n>.npy

Usage:
    python main.py collect --letter A --samples 15 --frames 20

Controls while running:
    SPACE  -> start/stop recording the current sample
    N      -> skip to save current buffer as a sample manually
    Q      -> quit

NOTE FOR THESIS PURPOSES:
You are encouraged to intentionally collect a SMALL and IMBALANCED
number of samples for some letters (e.g. only 2-3 samples for
visually complex letters like "M", "N", "S", "T") and a larger
number for simple ones (e.g. "L", "O"). This imbalance is exactly
what the thesis's Problem 2 (parameter estimation limitations) is
about, and it will show up clearly in train.py's training log.
"""

import os
import time
import cv2
import numpy as np

from utils import create_hands_detector, draw_landmarks, extract_feature


def collect_for_letter(letter, dataset_dir="dataset", n_samples=15,
                        frames_per_sample=20, cam_index=0):
    out_dir = os.path.join(dataset_dir, letter.upper())
    os.makedirs(out_dir, exist_ok=True)
    existing = len([f for f in os.listdir(out_dir) if f.endswith(".npy")])

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    hands = create_hands_detector(max_num_hands=1)

    recording = False
    buffer = []
    sample_count = existing

    print(f"[collector] Collecting samples for letter '{letter}'. "
          f"Existing samples: {existing}. Target new samples: {n_samples}.")
    print("Press SPACE to start/stop recording a sample, Q to quit.")

    while sample_count < existing + n_samples:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            draw_landmarks(frame, hand_landmarks)
            if recording:
                feat = extract_feature(hand_landmarks)
                buffer.append(feat)

        status = "RECORDING" if recording else "idle"
        cv2.putText(frame, f"Letter: {letter}  Sample: {sample_count+1}/{existing+n_samples}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Status: {status}  Frames buffered: {len(buffer)}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "SPACE=start/stop  Q=quit",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("FSL Data Collector - Original HMM Simulation", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            recording = not recording
            if not recording and len(buffer) > 0:
                # auto-save when stopping
                seq = np.array(buffer)
                fname = os.path.join(out_dir, f"sample_{sample_count}_{int(time.time())}.npy")
                np.save(fname, seq)
                print(f"[collector] Saved {fname}  shape={seq.shape}")
                sample_count += 1
                buffer = []
        elif key == ord('q'):
            break

        if recording and len(buffer) >= frames_per_sample:
            seq = np.array(buffer)
            fname = os.path.join(out_dir, f"sample_{sample_count}_{int(time.time())}.npy")
            np.save(fname, seq)
            print(f"[collector] Saved {fname}  shape={seq.shape}")
            sample_count += 1
            buffer = []
            recording = False

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"[collector] Done. Total samples for '{letter}': {sample_count}")