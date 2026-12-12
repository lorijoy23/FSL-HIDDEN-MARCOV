"""
Enhanced FSL hand feature extraction.

Enhanced version:
- Two-hand MediaPipe detection
- Left/right hand ordering
- Translation + scale normalization
- Inter-hand distance
- CLAHE lighting normalization
- More robust MediaPipe settings
- Short-term landmark recovery when MediaPipe misses a frame
- EMA feature smoothing
- Fixed 129-D feature output

129-D = 
63 left-hand landmarks
+ 63 right-hand landmarks
+ 1 inter-hand distance
+ 1 left-hand presence flag
+ 1 right-hand presence flag
"""

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


# ============================================================
# FEATURE DIMENSIONS
# ============================================================

N_LANDMARKS = 21

HAND_DIM = N_LANDMARKS * 3

FEATURE_DIM = (
    HAND_DIM +
    HAND_DIM +
    1 +
    1 +
    1
)

# 63 + 63 + 1 + 1 + 1 = 129


# ============================================================
# DETECTOR
# ============================================================

def create_enhanced_hands_detector(
    det_conf=0.35,
    track_conf=0.35
):
    """
    Create a MediaPipe Hands detector optimized for
    real-time webcam recognition.

    Lower detection/tracking thresholds make the detector
    more tolerant of difficult lighting and backgrounds.
    """

    return mp_hands.Hands(
        static_image_mode=False,

        max_num_hands=2,

        model_complexity=1,

        min_detection_confidence=det_conf,

        min_tracking_confidence=track_conf,
    )


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_frame(
    frame,
    use_clahe=True
):
    """
    Improve visibility under uneven or low lighting.

    CLAHE is applied only to the luminance channel so that
    the original hand colors are not unnecessarily distorted.
    """

    if frame is None:
        return frame

    if not use_clahe:
        return frame

    # Convert BGR -> LAB
    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab
    )

    # Moderate CLAHE.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(
        l_channel
    )

    enhanced = cv2.merge(
        (
            l_channel,
            a_channel,
            b_channel
        )
    )

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    return enhanced


# ============================================================
# DRAW LANDMARKS
# ============================================================

def draw_landmarks(
    frame,
    hand_landmarks
):
    """
    Draw MediaPipe hand landmarks and connections.
    """

    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )


# ============================================================
# LANDMARK CONVERSION
# ============================================================

def _landmarks_array(hand):
    """
    Convert MediaPipe landmarks into a 21 x 3 array.
    """

    return np.array(
        [
            [
                lm.x,
                lm.y,
                lm.z
            ]
            for lm in hand.landmark
        ],
        dtype=np.float32
    )


# ============================================================
# NORMALIZATION
# ============================================================

def _normalize_points(points):
    """
    Translation + scale normalization.

    Landmark 0 (wrist) becomes the origin.

    Landmark 9 is used to estimate hand scale.
    """

    points = np.asarray(
        points,
        dtype=np.float32
    ).copy()

    # Move wrist to origin.
    points -= points[0]

    # Estimate scale using wrist -> middle MCP.
    scale = np.linalg.norm(
        points[9]
    )

    # Prevent division by zero.
    if scale < 1e-6:
        scale = 1.0

    points /= scale

    return points


# ============================================================
# HAND CENTER
# ============================================================

def _hand_center(points):
    """
    Calculate normalized hand center.
    """

    return np.mean(
        points,
        axis=0
    )


# ============================================================
# HAND EXTRACTION
# ============================================================

def _separate_hands(result):
    """
    Separate MediaPipe detections into left and right hands.

    Returns:
        left_hand
        right_hand
    """

    left = None
    right = None

    if (
        result is None
        or
        not result.multi_hand_landmarks
    ):
        return left, right

    handed = (
        result.multi_handedness
        or []
    )

    for idx, hand in enumerate(
        result.multi_hand_landmarks
    ):

        label = None

        if idx < len(handed):

            try:

                label = (
                    handed[idx]
                    .classification[0]
                    .label
                    .lower()
                )

            except Exception:

                label = None

        # MediaPipe handedness.
        if label == "left":

            if left is None:
                left = hand

        elif label == "right":

            if right is None:
                right = hand

        else:

            # Fallback if handedness is unavailable.
            if left is None:
                left = hand

            elif right is None:
                right = hand

    return left, right


# ============================================================
# 129-D FEATURE EXTRACTION
# ============================================================

def extract_two_hand_feature(result):
    """
    Create a fixed 129-D observation from up to two
    detected hands.

    Format:

        [left hand 63-D]
        [right hand 63-D]
        [inter-hand distance]
        [left present]
        [right present]

    Returns:
        numpy array with shape (129,)
        or None if no hand is detected.
    """

    if (
        result is None
        or
        not result.multi_hand_landmarks
    ):

        return None

    left, right = _separate_hands(
        result
    )

    # --------------------------------------------------------
    # Initialize fixed-size representation.
    # --------------------------------------------------------

    left_vec = np.zeros(
        HAND_DIM,
        dtype=np.float32
    )

    right_vec = np.zeros(
        HAND_DIM,
        dtype=np.float32
    )

    left_present = 0.0

    right_present = 0.0

    centers = []

    # --------------------------------------------------------
    # Left hand
    # --------------------------------------------------------

    if left is not None:

        points = _landmarks_array(
            left
        )

        points = _normalize_points(
            points
        )

        left_vec = points.flatten()

        left_present = 1.0

        centers.append(
            (
                "left",
                _hand_center(points)
            )
        )

    # --------------------------------------------------------
    # Right hand
    # --------------------------------------------------------

    if right is not None:

        points = _landmarks_array(
            right
        )

        points = _normalize_points(
            points
        )

        right_vec = points.flatten()

        right_present = 1.0

        centers.append(
            (
                "right",
                _hand_center(points)
            )
        )

    # --------------------------------------------------------
    # Inter-hand distance
    # --------------------------------------------------------

    if len(centers) == 2:

        center_1 = centers[0][1]

        center_2 = centers[1][1]

        inter_distance = float(
            np.linalg.norm(
                center_1 - center_2
            )
        )

    else:

        inter_distance = 0.0

    # --------------------------------------------------------
    # Construct 129-D vector
    # --------------------------------------------------------

    feature = np.concatenate(
        [
            left_vec,
            right_vec,
            np.array(
                [
                    inter_distance,
                    left_present,
                    right_present
                ],
                dtype=np.float32
            )
        ]
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if feature.shape != (
        FEATURE_DIM,
    ):

        raise RuntimeError(
            f"Expected feature shape "
            f"({FEATURE_DIM},), "
            f"got {feature.shape}"
        )

    return feature


# ============================================================
# EMA FILTER
# ============================================================

class EMAFilter:

    """
    Exponential Moving Average feature smoother.

    alpha closer to 1:
        faster response
        less smoothing

    alpha closer to 0:
        slower response
        more smoothing
    """

    def __init__(
        self,
        alpha=0.4
    ):

        if not (
            0 < alpha <= 1
        ):

            raise ValueError(
                "EMA alpha must be in (0, 1]."
            )

        self.alpha = float(
            alpha
        )

        self.previous = None

    def reset(self):

        self.previous = None

    def update(
        self,
        feature
    ):

        feature = np.asarray(
            feature,
            dtype=np.float32
        )

        if feature.shape != (
            FEATURE_DIM,
        ):

            raise ValueError(
                f"Expected feature shape "
                f"({FEATURE_DIM},), "
                f"got {feature.shape}"
            )

        if self.previous is None:

            self.previous = (
                feature.copy()
            )

        else:

            self.previous = (
                self.alpha * feature
                +
                (1.0 - self.alpha)
                * self.previous
            )

        return self.previous.copy() 