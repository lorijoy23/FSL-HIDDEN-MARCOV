"""
recognizer.py
================================================================
Real-time FSL alphabet recognition using ONLY the original/standard
HMM (Forward algorithm for likelihood scoring + Viterbi for hidden
state decoding). Builds recognized letters into a simple word.

On-screen it displays, per the thesis requirements:
    - Detected letter
    - Current recognized word
    - Current HMM hidden state (from Viterbi on the sliding window)
    - Emission probabilities (for the current observation, best model)
    - Transition probabilities (current state row, best model)
    - Recognition confidence
    - TOP-3 candidate letters with near-identical scores
      -> direct, visible evidence of PROBLEM 1 (emission ambiguity)
    - A live "decoding stability" flag
      -> direct, visible evidence of PROBLEM 3 (decoding difficulty)

Usage:
    python main.py run
"""

import time
from collections import deque, Counter

import cv2
import numpy as np
import joblib

from utils import create_hands_detector, draw_landmarks, extract_feature, Codebook
from hmm_model import DiscreteHMM


WINDOW_SIZE = 15          # number of frames considered per recognition attempt
STABILITY_FRAMES = 8      # consecutive stable detections needed to commit a letter
CONFIDENCE_COMMIT = 0.15  # min normalized confidence to accept a letter as "stable"


def softmax(x):
    x = np.array(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() + 1e-300)


def load_models(models_dir="models"):
    models_raw = joblib.load(f"{models_dir}/hmm_models.joblib")
    models = {letter: DiscreteHMM.from_dict(d) for letter, d in models_raw.items()}
    codebook = Codebook.load(f"{models_dir}/codebook.joblib")
    return models, codebook


def run_recognition(models_dir="models", cam_index=0, word_separator=" "):
    models, codebook = load_models(models_dir)
    letters = sorted(models.keys())
    print(f"[recognizer] Loaded {len(letters)} letter HMMs: {letters}")

    # Try to open camera with retries and backend selection
    cap = None
    for attempt in range(3):
        print(f"[recognizer] Attempting to open camera index {cam_index} (attempt {attempt+1}/3)...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if cap.isOpened():
            # Try to read a frame to verify camera is actually functional
            ret, _ = cap.read()
            if ret:
                print(f"[recognizer] ✓ Camera {cam_index} opened and functional")
                break
            else:
                print(f"[recognizer] ✗ Camera {cam_index} opened but cannot read frames. Retrying...")
                cap.release()
                cap = None
                time.sleep(0.5)
        else:
            print(f"[recognizer] ✗ Camera {cam_index} not available")
            cap = None
    
    if cap is None or not cap.isOpened():
        print(f"[recognizer] ✗ FATAL: Camera {cam_index} is not functional")
        print(f"[recognizer]   - Try closing other apps using camera (Zoom, Teams, etc.)")
        print(f"[recognizer]   - Try restarting your computer")
        print(f"[recognizer]   - Check if camera works in Windows Camera app first")
        return

    hands = create_hands_detector(max_num_hands=1)

    obs_buffer = deque(maxlen=WINDOW_SIZE)
    recent_predictions = deque(maxlen=STABILITY_FRAMES)
    current_word = ""
    last_committed_letter = None
    last_commit_time = 0

    print("[recognizer] Controls: SPACE = commit space, BACKSPACE = delete letter, "
          "C = clear word, Q = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[recognizer] ✗ Lost camera connection. Exiting...")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        detected_letter = "-"
        confidence = 0.0
        hidden_state = "-"
        top3_text = []
        emission_text = "-"
        transition_text = "-"
        decoding_flag = ""

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            draw_landmarks(frame, hand_landmarks)

            feat = extract_feature(hand_landmarks)
            symbol = codebook.quantize(feat)
            obs_buffer.append(symbol)

            if len(obs_buffer) >= 3:
                obs_seq = list(obs_buffer)

                # ---------------------------------------------------
                # STEP 5: FORWARD ALGORITHM - score every letter model
                # ---------------------------------------------------
                log_likelihoods = {}
                for letter, hmm in models.items():
                    _, _, ll = hmm.forward(obs_seq)
                    log_likelihoods[letter] = ll

                # rank candidates by likelihood (highest = best)
                ranked = sorted(log_likelihoods.items(), key=lambda kv: kv[1], reverse=True)
                best_letter, best_ll = ranked[0]

                # Confidence uses per-frame log-likelihoods rather than raw
                # sequence scores. This reduces dependence on window length
                # and makes the softmax less prone to saturation.
                n_obs = max(len(obs_seq), 1)
                normalized_scores = [(lt, ll / n_obs) for lt, ll in ranked]

                # Temperature controls how sharply score differences map
                # to relative probabilities. This is a calibration setting,
                # not an artificial accuracy multiplier.
                CONFIDENCE_TEMPERATURE = 2.0
                probs = softmax(
                    [score / CONFIDENCE_TEMPERATURE for _, score in normalized_scores]
                )
                confidence = float(probs[0])

                detected_letter = best_letter
                top3 = normalized_scores[:3]
                top3_probs = probs[:3]
                top3_text = [
                    f"{lt}:{p*100:.1f}%"
                    for (lt, _), p in zip(top3, top3_probs)
                ]

                # PROBLEM 1 evidence: flag cases where the top two
                # candidates are close in relative probability.
                if len(top3_probs) >= 2 and (top3_probs[0] - top3_probs[1]) < 0.15:
                    decoding_flag += " [AMBIGUOUS EMISSION - Problem 1]"

                # ---------------------------------------------------
                # STEP 6: VITERBI ALGORITHM - decode hidden states
                # ---------------------------------------------------
                best_hmm = models[best_letter]
                path, path_logprob = best_hmm.viterbi(obs_seq)
                hidden_state = f"S{path[-1]}  (path_logprob={path_logprob:.2f})"

                # PROBLEM 3 evidence: state oscillation within the window
                # (the decoded path keeps flipping back and forth instead
                # of moving monotonically through the gesture) indicates
                # the standard Viterbi is struggling with this sequence.
                flips = sum(1 for i in range(1, len(path)) if path[i] != path[i - 1])
                if flips > len(path) // 2:
                    decoding_flag += " [UNSTABLE STATE PATH - Problem 3]"

                # display emission / transition rows for current state
                cur_state = path[-1]
                cur_symbol = obs_seq[-1]
                emission_text = (
                    f"b_{cur_state}(o={cur_symbol}) = {best_hmm.B[cur_state, cur_symbol]:.4f}"
                )
                trans_row = best_hmm.A[cur_state]
                transition_text = "A[state {}] = [{}]".format(
                    cur_state, ", ".join(f"{v:.2f}" for v in trans_row)
                )

                recent_predictions.append(best_letter)

        # -------------------------------------------------------------
        # simple word-building logic based on stability of recent preds
        # -------------------------------------------------------------
        if len(recent_predictions) == STABILITY_FRAMES:
            most_common, count = Counter(recent_predictions).most_common(1)[0]
            stable_ratio = count / STABILITY_FRAMES
            now = time.time()
            if (stable_ratio >= 0.7 and confidence >= CONFIDENCE_COMMIT
                    and (most_common != last_committed_letter or now - last_commit_time > 2.0)):
                current_word += most_common
                last_committed_letter = most_common
                last_commit_time = now
                recent_predictions.clear()

        # -------------------------------------------------------------
        # HUD overlay
        # -------------------------------------------------------------
        y = 30
        lines = [
            f"Detected Letter: {detected_letter}   Relative Confidence: {confidence*100:.1f}%",
            f"Word: {current_word}_",
            f"Hidden State (Viterbi): {hidden_state}",
            f"Emission Prob: {emission_text}",
            f"Transition Row: {transition_text}",
            f"Top-3 Candidates: {'  '.join(top3_text)}",
        ]
        for line in lines:
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 1, cv2.LINE_AA)
            y += 24

        if decoding_flag:
            cv2.putText(frame, decoding_flag.strip(), (10, y + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, "SPACE=space  BACKSPACE=delete  C=clear  Q=quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.namedWindow("FSL Recognition - Original HMM (Thesis Simulation)", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            "FSL Recognition - Original HMM (Thesis Simulation)",
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN   
        )

        cv2.imshow("FSL Recognition - Original HMM (Thesis Simulation)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == 32:  # SPACE
            current_word += word_separator
        elif key == 8:   # BACKSPACE
            current_word = current_word[:-1]
        elif key == ord('c'):
            current_word = ""

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"[recognizer] Final word: '{current_word}'")
