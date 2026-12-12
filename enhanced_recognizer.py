"""
Real-time recognition using the Enhanced GMM-HMM for FSL.

Features:
- MediaPipe hand detection
- 129-D enhanced features
- EMA feature smoothing
- Adaptive temporal-weighted Viterbi
- Per-letter calibrated score thresholds
- Stable prediction before committing
- One-letter-at-a-time recognition
- Hand-release reset between letters
- Word building
- Unknown/rejected gesture handling
"""

import cv2
import numpy as np
import joblib
import json

from collections import deque, Counter

from enhanced_features import (
    create_enhanced_hands_detector,
    draw_landmarks,
    preprocess_frame,
    extract_two_hand_feature,
    EMAFilter,
)

from enhanced_hmm import GMMHMM


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 30

# Number of recent predictions used for stability.
SMOOTHING_WINDOW = 7

# Number of identical/stable predictions required
# before a letter can be committed.
STABLE_REQUIRED = 5

# Number of consecutive frames without a detected hand
# required before the system becomes ready for the next letter.
RELEASE_FRAMES_REQUIRED = 8

# Adaptive temporal weighting.
TEMPORAL_ALPHA = 0.75

# Relative probabilities are only informational.
CONFIDENCE_TEMPERATURE = 5.0

# Optional learned temperature from held-out validation data.
# If present, it replaces the fallback temperature above.
CALIBRATION_PATH = "viterbi_calibration.json"

# The existing score_thresholds.json was created from raw Viterbi scores.
# Live recognition below uses score-per-effective-frame, so convert the
# legacy raw threshold to the same scale before comparing.
THRESHOLDS_ARE_RAW = True
THRESHOLD_REFERENCE_WEIGHT = 15.0

# Keep rejection enabled for the final system. Set False temporarily only
# when diagnosing whether the best-scoring class is correct.
REJECTION_ENABLED = True 

# Minimum observations before running recognition.
MIN_SEQUENCE_LENGTH = 15

# EMA smoothing.
EMA_ALPHA = 1.0


# ============================================================
# MODEL LOADING
# ============================================================

def load_models(models_dir="models_enhanced"):

    model_path = f"{models_dir}/gmm_hmm_models.joblib"

    raw = joblib.load(model_path)

    models = {
        key: GMMHMM.from_dict(value)
        for key, value in raw.items()
    }

    threshold_path = f"{models_dir}/score_thresholds.json"

    try:

        with open(
            threshold_path,
            "r",
            encoding="utf-8"
        ) as f:

            thresholds = json.load(f)

        thresholds = {
            key: float(value)
            for key, value in thresholds.items()
        }

    except FileNotFoundError:

        print(
            "WARNING: score_thresholds.json not found."
        )

        thresholds = {}

    return models, thresholds


def load_confidence_temperature(models_dir):
    """Load learned temperature if a calibration file exists."""
    path = f"{models_dir}/{CALIBRATION_PATH}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        value = float(data.get("temperature", CONFIDENCE_TEMPERATURE))
        return max(value, 1e-8)
    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError):
        return float(CONFIDENCE_TEMPERATURE)


# ============================================================
# MAJORITY VOTE
# ============================================================

def majority_vote(labels, window=7):

    if not labels:
        return None

    recent = list(labels)[-window:]

    if not recent:
        return None

    return Counter(
        recent
    ).most_common(1)[0][0]


# ============================================================
# RELATIVE SCORE PROBABILITY
# ============================================================

def score_confidence(
    scores,
    temporal_weights,
    temperature=10.0
):

    if not scores:
        return {}

    total_weight = float(
        np.sum(temporal_weights)
    )

    if total_weight <= 0:
        total_weight = 1.0

    # Normalize scores by effective sequence weight.
    average_scores = {
        label: float(score) / total_weight
        for label, score in scores.items()
    }

    labels = list(
        average_scores.keys()
    )

    values = np.asarray(
        [
            average_scores[label]
            for label in labels
        ],
        dtype=np.float64
    )

    temperature = max(
        float(temperature),
        1e-8
    )

    values = values / temperature

    # Numerical stability.
    values -= np.max(values)

    exp_values = np.exp(values)

    probabilities = (
        exp_values /
        (
            np.sum(exp_values)
            + 1e-300
        )
    )

    return {
        label: float(probability)
        for label, probability
        in zip(labels, probabilities)
    }


# ============================================================
# REAL-TIME RECOGNITION
# ============================================================

def run_recognition(
    models_dir="models_enhanced",
    cam_index=0
):

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    models, thresholds = load_models(
        models_dir
    )

    if not models:

        raise RuntimeError(
            f"No trained models found in "
            f"'{models_dir}'."
        )

    print("=" * 60)
    print("ENHANCED FSL GMM-HMM RECOGNITION")
    print("=" * 60)
    print("Models:", models_dir)
    print("Number of models:", len(models))
    print("Letters:", sorted(models.keys()))
    print("=" * 60)

    if len(models) != 26:

        print(
            "WARNING: Expected 26 letter models."
        )

    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    hands = create_enhanced_hands_detector()

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    ema = EMAFilter(
        alpha=EMA_ALPHA
    )

    # --------------------------------------------------------
    # Observation buffer
    # --------------------------------------------------------

    obs_buffer = deque(
        maxlen=WINDOW_SIZE
    )

    # --------------------------------------------------------
    # Prediction history
    # --------------------------------------------------------

    prediction_history = deque(
        maxlen=SMOOTHING_WINDOW
    )

    # --------------------------------------------------------
    # State variables
    # --------------------------------------------------------

    committed_word = ""

    committed_this_gesture = False

    no_hand_count = RELEASE_FRAMES_REQUIRED

    stable_count = 0

    last_candidate = None

    current_prediction = "-"

    current_score = 0.0

    current_threshold = 0.0

    current_relative_confidence = 0.0

    current_status = "READY"

    current_hidden_state = "-"

    # --------------------------------------------------------
    # Open webcam
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        cam_index,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap = cv2.VideoCapture(
            cam_index
        )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open camera {cam_index}."
        )

    print()
    print("Camera opened successfully.")
    print()
    print("CONTROLS")
    print("  Q = Quit")
    print("  C = Clear word")
    print()
    print("Show one sign at a time.")
    print("After a letter is accepted, remove")
    print("your hand before showing the next letter.")
    print()

    # ========================================================
    # MAIN LOOP
    # ========================================================

    try:

        while True:

            # ------------------------------------------------
            # Capture
            # ------------------------------------------------

            ok, frame = cap.read()

            if not ok:
                break

            # Mirror webcam.
            frame = cv2.flip(
                frame,
                1
            )

            # ------------------------------------------------
            # Preprocess
            # ------------------------------------------------

            # ------------------------------------------------
            # MediaPipe
            # ------------------------------------------------
            # Use the original camera frame for MediaPipe detection.
            # CLAHE/preprocessing can be useful for feature robustness,
            # but should not be forced into the detector because it can
            # reduce detection quality under some lighting conditions.

            result = hands.process(
                cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )
            )

            hand_detected = (
                result.multi_hand_landmarks
                is not None
                and
                len(result.multi_hand_landmarks) > 0
            )

            # ------------------------------------------------
            # HAND DETECTED
            # ------------------------------------------------

            if hand_detected:

                no_hand_count = 0

                # Draw MediaPipe landmarks.
                for hand in result.multi_hand_landmarks:

                    draw_landmarks(
                        frame,
                        hand
                    )

                # Extract 129-D feature.
                feat = extract_two_hand_feature(
                    result
                )

                if feat is not None:

                    feat = np.asarray(
                        feat,
                        dtype=np.float64
                    )

                    # Safety check.
                    if feat.shape == (129,):

                        feat = ema.update(
                            feat
                        )

                        obs_buffer.append(
                            feat
                        )

            # ------------------------------------------------
            # NO HAND DETECTED
            # ------------------------------------------------

            else:

                no_hand_count += 1

                # Don't immediately clear the buffer.
                # This prevents one missed MediaPipe frame
                # from destroying the current gesture.
                if no_hand_count >= RELEASE_FRAMES_REQUIRED:

                    obs_buffer.clear()

                    prediction_history.clear()

                    ema.reset()

                    stable_count = 0

                    last_candidate = None

                    current_prediction = "-"

                    current_score = 0.0

                    current_threshold = 0.0

                    current_relative_confidence = 0.0

                    current_hidden_state = "-"

                    if committed_this_gesture:

                        committed_this_gesture = False

                    current_status = "READY - SHOW NEXT SIGN"

            # ------------------------------------------------
            # Recognition
            # ------------------------------------------------

            if (
                hand_detected
                and
                not committed_this_gesture
                and
                len(obs_buffer) >= MIN_SEQUENCE_LENGTH
            ):

                observations = list(
                    obs_buffer
                )

                scores = {}

                paths = {}

                temporal_weights = None

                # --------------------------------------------
                # Run adaptive Viterbi for every letter.
                # --------------------------------------------

                for letter, model in models.items():

                    states, score, weights = (
                        model.adaptive_viterbi(
                            observations,
                            alpha=TEMPORAL_ALPHA
                        )
                    )

                    scores[letter] = float(
                        score
                    )

                    paths[letter] = states

                    if temporal_weights is None:

                        temporal_weights = weights

                # --------------------------------------------
                # Normalize scores
                # --------------------------------------------

                total_weight = float(
                    np.sum(temporal_weights)
                )

                if total_weight <= 0:

                    total_weight = 1.0

                normalized_scores = {

                    letter:
                    score / total_weight

                    for letter, score
                    in scores.items()
                }

                # --------------------------------------------
                # Rank
                # --------------------------------------------

                ranked = sorted(
                    normalized_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                if ranked:

                    best_letter = ranked[0][0]

                    best_score = ranked[0][1]

                    raw_threshold = thresholds.get(
                        best_letter,
                        -np.inf
                    )

                    # Thresholds from the original calibration file are raw
                    # Viterbi scores. Convert them to the same per-frame
                    # scale used by best_score. The Kaggle pseudo-sequences
                    # used for that calibration contain 15 repeated frames,
                    # so their adaptive temporal weight is 15.
                    if THRESHOLDS_ARE_RAW and np.isfinite(raw_threshold):
                        best_threshold = (
                            float(raw_threshold)
                            / max(THRESHOLD_REFERENCE_WEIGHT, 1e-8)
                        )
                    else:
                        best_threshold = float(raw_threshold)

                    relative_probabilities = score_confidence(
                    scores,
                    temporal_weights,
                    temperature=CONFIDENCE_TEMPERATURE
                    )

                    relative_confidence = (
                        relative_probabilities.get(
                            best_letter,
                            0.0
                        )
                    )

                    # ----------------------------------------
                    # Hidden state
                    # ----------------------------------------

                    if paths.get(best_letter):

                        hidden_state = (
                            f"S{paths[best_letter][-1] + 1}"
                        )

                    else:

                        hidden_state = "-"

                    current_prediction = best_letter

                    current_score = best_score

                    current_threshold = best_threshold

                    current_relative_confidence = (
                        relative_confidence
                    )

                    current_hidden_state = (
                        hidden_state
                    )

                    # ----------------------------------------
                    # Check absolute threshold
                    # ----------------------------------------

                    passes_threshold = (
                        (not REJECTION_ENABLED)
                        or best_score >= best_threshold
                    )

                    if passes_threshold:

                        # ------------------------------------
                        # Stability checking
                        # ------------------------------------

                        prediction_history.append(
                            best_letter
                        )

                        stable_label = majority_vote(
                            prediction_history,
                            SMOOTHING_WINDOW
                        )

                        if stable_label == last_candidate:

                            stable_count += 1

                        else:

                            last_candidate = stable_label

                            stable_count = 1

                        current_status = (
                            f"STABLE {stable_label} "
                            f"{stable_count}/{STABLE_REQUIRED}"
                        )

                        # ------------------------------------
                        # COMMIT LETTER
                        # ------------------------------------

                        if (
                            stable_label is not None
                            and
                            stable_count >= STABLE_REQUIRED
                        ):

                            committed_word += (
                                stable_label
                            )

                            committed_this_gesture = True

                            current_prediction = (
                                stable_label
                            )

                            current_status = (
                                f"ACCEPTED {stable_label} "
                                f"| REMOVE HAND"
                            )

                            # Keep the accepted letter visible.
                            stable_count = 0

                            last_candidate = None

                    else:

                        # ------------------------------------
                        # Reject
                        # ------------------------------------

                        prediction_history.clear()

                        stable_count = 0

                        last_candidate = None

                        current_prediction = "UNKNOWN"

                        current_relative_confidence = 0.0

                        current_hidden_state = "-"

                        current_status = (
                            f"REJECTED "
                            f"(best={best_letter})"
                        )

            # ------------------------------------------------
            # Status when waiting for hand release
            # ------------------------------------------------

            if (
                hand_detected
                and
                committed_this_gesture
            ):

                current_status = (
                    f"LETTER '{current_prediction}' "
                    f"COMMITTED - REMOVE HAND"
                )

            # ------------------------------------------------
            # Draw UI
            # ------------------------------------------------

            # Header
            cv2.putText(
                frame,
                "ENHANCED FSL GMM-HMM",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Prediction
            cv2.putText(
                frame,
                f"Prediction: {current_prediction}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Relative confidence
            cv2.putText(
                frame,
                f"Relative confidence: "
                f"{current_relative_confidence * 100:.1f}%",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Score
            cv2.putText(
                frame,
                f"Score: {current_score:.2f}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Threshold
            cv2.putText(
                frame,
                f"Threshold: {current_threshold:.2f}",
                (10, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Decision margin
            margin = current_score - current_threshold
            cv2.putText(
                frame,
                f"Margin: {margin:.2f}",
                (10, 168),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Hidden state
            cv2.putText(
                frame,
                f"Hidden state: {current_hidden_state}",
                (10, 193),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Hand detection
            hand_text = (
                "HAND: DETECTED"
                if hand_detected
                else "HAND: NOT DETECTED"
            )

            cv2.putText(
                frame,
                hand_text,
                (10, 218),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if hand_detected
                else (0, 0, 255),
                2
            )

            # Frame buffer
            cv2.putText(
                frame,
                f"Frames: "
                f"{len(obs_buffer)}/{WINDOW_SIZE}",
                (10, 243),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Status
            cv2.putText(
                frame,
                f"Status: {current_status}",
                (10, 273),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # Word
            cv2.putText(
                frame,
                f"WORD: {committed_word}",
                (10, 308),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Instructions
            cv2.putText(
                frame,
                "Q=Quit   C=Clear",
                (10, 338),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # ------------------------------------------------
            # Top 3 models
            # ------------------------------------------------

            if hand_detected and len(obs_buffer) >= MIN_SEQUENCE_LENGTH:

                try:

                    top_models = sorted(
                        normalized_scores.items(),
                        key=lambda x: x[1],
                        reverse=True
                    )[:3]

                    # Diagnostic Top-3 display.
                    # Shows rank, letter, normalized score, and gap from winner.
                    if top_models:
                        winner_score = top_models[0][1]
                        for rank, (letter, score) in enumerate(top_models, start=1):
                            gap = score - winner_score
                            diagnostic_text = (
                                f"{rank}. {letter}  "
                                f"score={score:.2f}  "
                                f"gap={gap:.2f}"
                            )

                            cv2.putText(
                                frame,
                                diagnostic_text,
                                (10, 345 + (rank - 1) * 23),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1
                            )

                except Exception:

                    pass

            # ------------------------------------------------
            # Show webcam
            # ------------------------------------------------

            cv2.imshow(
                "Enhanced FSL GMM-HMM",
                frame
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            # Quit
            if key == ord("q"):

                break

            # Clear word
            if key == ord("c"):

                committed_word = ""

                committed_this_gesture = False

                obs_buffer.clear()

                prediction_history.clear()

                ema.reset()

                stable_count = 0

                last_candidate = None

                current_prediction = "-"

                current_score = 0.0

                current_threshold = 0.0

                current_relative_confidence = 0.0

                current_hidden_state = "-"

                current_status = (
                    "CLEARED - READY"
                )

    finally:

        cap.release()

        hands.close()

        cv2.destroyAllWindows()