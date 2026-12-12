"""Real-time recognition using the proposed Enhanced GMM-HMM."""

import time
from collections import deque, Counter
import cv2
import numpy as np
import joblib

from enhanced_features import (
    create_enhanced_hands_detector,
    draw_landmarks,
    preprocess_frame,
    extract_two_hand_feature,
    EMAFilter,
)
from enhanced_hmm import GMMHMM, normalized_confidence

WINDOW_SIZE = 20
SMOOTHING_WINDOW = 7
CONFIDENCE_THRESHOLD = 0.45
TEMPORAL_ALPHA = 0.75


def load_models(models_dir="models_enhanced"):
    raw = joblib.load(f"{models_dir}/gmm_hmm_models.joblib")
    return {k: GMMHMM.from_dict(v) for k, v in raw.items()}


def majority_vote(labels, window=7):
    if not labels:
        return None
    recent = list(labels)[-window:]
    return Counter(recent).most_common(1)[0][0]


def run_recognition(models_dir="models_enhanced", cam_index=0):
    models = load_models(models_dir)
    hands = create_enhanced_hands_detector()
    ema = EMAFilter(alpha=0.4)
    obs_buffer = deque(maxlen=WINDOW_SIZE)
    prediction_history = deque(maxlen=SMOOTHING_WINDOW)

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam_index}.")

    print("Enhanced recognizer running. Press Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            processed = preprocess_frame(frame)
            result = hands.process(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))

            if result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks:
                    draw_landmarks(frame, hand)
                feat = extract_two_hand_feature(result)
                if feat is not None:
                    feat = ema.update(feat)
                    obs_buffer.append(feat)

            label = "-"
            confidence = 0.0
            hidden = "-"
            status = "WAITING"

            if len(obs_buffer) >= 3:
                scores = {}
                paths = {}
                for letter, model in models.items():
                    states, score, _ = model.adaptive_viterbi(
                        list(obs_buffer), alpha=TEMPORAL_ALPHA
                    )
                    scores[letter] = score
                    paths[letter] = states

                ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                probs = normalized_confidence(scores)
                label = ranked[0][0]
                confidence = float(probs[np.argsort([-v for _, v in ranked])[0]]) if len(probs) else 0.0
                # Simpler and exact mapping of sorted letters to softmax output:
                ranked_letters = [x[0] for x in ranked]
                raw_probs = normalized_confidence({k: scores[k] for k in ranked_letters})
                confidence = float(raw_probs[0])
                hidden = f"S{paths[label][-1] + 1}"

                prediction_history.append(label)
                stable_label = majority_vote(prediction_history, SMOOTHING_WINDOW)
                if confidence >= CONFIDENCE_THRESHOLD:
                    status = f"ACCEPT {stable_label}"
                else:
                    status = "AMBIGUOUS -> SMOOTHING"

                top = "  ".join(f"{lt}:{p*100:.1f}%" for lt, p in zip(ranked[:3], raw_probs[:3]))
                cv2.putText(frame, f"Top: {top}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

            cv2.putText(frame, f"Prediction: {label}  Conf: {confidence*100:.1f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, f"Hidden state: {hidden}  {status}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
            cv2.putText(frame, f"Frames: {len(obs_buffer)}/{WINDOW_SIZE}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            cv2.imshow("Enhanced FSL GMM-HMM", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()