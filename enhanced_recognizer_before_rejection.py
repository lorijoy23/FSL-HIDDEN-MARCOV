"""Real-time recognition using the proposed Enhanced GMM-HMM."""

import cv2
import numpy as np
import joblib
from collections import deque, Counter

from enhanced_features import (
    create_enhanced_hands_detector,
    draw_landmarks,
    preprocess_frame,
    extract_two_hand_feature,
    EMAFilter,
)

from enhanced_hmm import GMMHMM


WINDOW_SIZE = 20
SMOOTHING_WINDOW = 7
CONFIDENCE_THRESHOLD = 0.45
TEMPORAL_ALPHA = 0.75
CONFIDENCE_TEMPERATURE = 10.0
MIN_SEQUENCE_LENGTH = 3


def load_models(models_dir="models_enhanced"):
    path = f"{models_dir}/gmm_hmm_models.joblib"

    raw = joblib.load(path)

    return {
        k: GMMHMM.from_dict(v)
        for k, v in raw.items()
    }


def majority_vote(labels, window=7):
    if not labels:
        return None

    recent = list(labels)[-window:]

    if not recent:
        return None

    return Counter(recent).most_common(1)[0][0]


def score_confidence(scores, temporal_weights, temperature=10.0):
    """
    Convert Viterbi scores into relative confidence.

    Scores are first normalized by the total temporal weight,
    then temperature-scaled softmax is applied.
    """

    if not scores:
        return {}

    total_weight = float(np.sum(temporal_weights))

    if total_weight <= 0:
        total_weight = 1.0

    average_scores = {
        label: float(score) / total_weight
        for label, score in scores.items()
    }

    labels = list(average_scores.keys())

    values = np.asarray(
        [average_scores[label] for label in labels],
        dtype=np.float64
    )

    temperature = max(float(temperature), 1e-8)

    values = values / temperature

    values -= np.max(values)

    exp_values = np.exp(values)

    probabilities = exp_values / (
        np.sum(exp_values) + 1e-300
    )

    return {
        label: float(probability)
        for label, probability in zip(labels, probabilities)
    }


def run_recognition(
    models_dir="models_enhanced",
    cam_index=0
):

    models = load_models(models_dir)

    if not models:
        raise RuntimeError(
            f"No trained models found in '{models_dir}'."
        )

    print("Loaded models:", list(models.keys()))

    hands = create_enhanced_hands_detector()

    ema = EMAFilter(alpha=0.4)

    obs_buffer = deque(maxlen=WINDOW_SIZE)

    prediction_history = deque(
        maxlen=SMOOTHING_WINDOW
    )

    cap = cv2.VideoCapture(
        cam_index,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {cam_index}."
        )

    print("Enhanced recognizer running. Press Q to quit.")

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            processed = preprocess_frame(frame)

            result = hands.process(
                cv2.cvtColor(
                    processed,
                    cv2.COLOR_BGR2RGB
                )
            )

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

            if len(obs_buffer) >= MIN_SEQUENCE_LENGTH:

                scores = {}
                paths = {}
                temporal_weights = None

                observations = list(obs_buffer)

                for letter, model in models.items():

                    states, score, weights = (
                        model.adaptive_viterbi(
                            observations,
                            alpha=TEMPORAL_ALPHA
                        )
                    )

                    scores[letter] = score
                    paths[letter] = states

                    if temporal_weights is None:
                        temporal_weights = weights

                probabilities = score_confidence(
                    scores,
                    temporal_weights,
                    temperature=CONFIDENCE_TEMPERATURE
                )

                ranked = sorted(
                    probabilities.items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                if ranked:

                    label = ranked[0][0]
                    confidence = ranked[0][1]

                    if paths.get(label):
                        hidden = f"S{paths[label][-1] + 1}"

                    prediction_history.append(label)

                    stable_label = majority_vote(
                        prediction_history,
                        SMOOTHING_WINDOW
                    )

                    if confidence >= CONFIDENCE_THRESHOLD:

                        status = f"ACCEPT {stable_label}"

                    else:

                        status = (
                            f"AMBIGUOUS -> SMOOTHING "
                            f"{stable_label}"
                        )

                top = "  ".join(
                    f"{letter}:{prob * 100:.1f}%"
                    for letter, prob in ranked[:3]
                )

                cv2.putText(
                    frame,
                    f"Top: {top}",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1
                )

            cv2.putText(
                frame,
                f"Prediction: {label}  "
                f"Conf: {confidence * 100:.1f}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hidden state: {hidden}  {status}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frames: "
                f"{len(obs_buffer)}/{WINDOW_SIZE}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "Enhanced FSL GMM-HMM",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        hands.close()
        cv2.destroyAllWindows()