"""
utils.py
================================================================
Hand detection (MediaPipe) + feature extraction + discretization
================================================================
The ORIGINAL HMM (see hmm_model.py) only works on DISCRETE
observation symbols (Step 4 of the "Existing Algorithm": B = b_i(ot),
ot drawn from vocabulary V). Camera/landmark data is continuous, so
a vector-quantization step (K-Means codebook) is required to convert
each frame's hand-landmark feature vector into a single symbol id.

This quantization step is itself a natural source of PROBLEM 1
(emission probability ambiguity): two visually similar gestures
(e.g. static "Ii" vs a slightly bent version of "Jj", or "M/N/S")
can land in the SAME codebook cluster, meaning the HMM literally
cannot tell them apart from the observation alone.
"""

import numpy as np
import cv2
import mediapipe as mp
import joblib
import os
import pickle


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

N_LANDMARKS = 21
FEATURE_DIM = N_LANDMARKS * 3  # x, y, z per landmark, single hand


def create_hands_detector(max_num_hands=1, det_conf=0.5, track_conf=0.4):
    """
    Create a MediaPipe Hands detector instance.

    Slightly lower confidence thresholds than MediaPipe's own defaults
    (0.5 for both) so borderline detections in dim/low-contrast frames
    are not thrown away outright. Pair this with `enhance_low_light()`
    below, which is the part that actually helps the detector "see"
    the hand in the dark rather than just accepting weaker guesses.
    """
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=max_num_hands,
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf,
    )


def enhance_low_light(
    frame,
    brightness_threshold=95,
    clahe_clip=3.0,
    clahe_grid=(8, 8),
):
    """
    Adaptive low-light preprocessing for MediaPipe hand detection.

    MediaPipe's palm/hand detector is a contrast-based model: in a dim
    room the hand and the background collapse into similar grey values,
    so detection confidence drops even though a human can still clearly
    see the hand. This brightens and locally contrast-enhances the frame
    *before* it reaches MediaPipe so edges/contours of the hand become
    visible again.

    Only touches the frame when it is actually dim (mean luma below
    `brightness_threshold` on a 0-255 scale) - well-lit frames are
    returned completely unchanged, so this never second-guesses
    MediaPipe when the lighting is already fine.

    Steps for a dark frame:
      1) Gamma correction - brightens shadows/midtones. Darker frames
         get a stronger boost (smaller gamma exponent).
      2) CLAHE on the L channel of LAB - restores local contrast/edges
         around the hand without blowing out colors, the same
         technique already used by enhanced_features.preprocess_frame.
    """
    if frame is None:
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))

    if mean_brightness >= brightness_threshold:
        return frame

    # --- 1) Gamma correction --------------------------------------
    gamma = float(np.clip(brightness_threshold / max(mean_brightness, 1.0), 1.0, 3.0))
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
    ).astype("uint8")
    brightened = cv2.LUT(frame, table)

    # --- 2) CLAHE on luminance only ---------------------------------
    lab = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    l_channel = clahe.apply(l_channel)
    enhanced = cv2.merge((l_channel, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced


def draw_landmarks(frame, hand_landmarks):
   

    landmark_style = mp_drawing.DrawingSpec(
        color=(0, 0, 255),      # Red (BGR)
        thickness=-1,
        circle_radius=5
    )

    connection_style = mp_drawing.DrawingSpec(
        color=(255, 255, 255),  # White (BGR)
        thickness=2,
        circle_radius=2
    )

    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        landmark_style,
        connection_style,
    )


def landmarks_to_vector(hand_landmarks):
    """Flatten MediaPipe landmarks into a raw (63,) numpy vector."""
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    return pts.flatten()


def normalize_landmarks(vec):
    """
    Translation + scale invariant normalization.

    - Wrist (landmark 0) is used as the local origin.
    - Vector is scaled by the distance wrist->middle-finger-MCP (landmark 9)
      so that hand size / distance-from-camera does not change the feature.

    This is a STANDARD preprocessing step (not a thesis "enhancement"):
    it simply lets the raw landmark coordinates be compared meaningfully.
    It does NOT fix ambiguity between visually similar gestures - it only
    removes translation/scale differences.
    """
    pts = vec.reshape(N_LANDMARKS, 3).copy()
    origin = pts[0].copy()
    pts -= origin
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts /= scale
    return pts.flatten()


def extract_feature(hand_landmarks):
    """Full pipeline: MediaPipe landmarks -> normalized feature vector."""
    raw = landmarks_to_vector(hand_landmarks)
    return normalize_landmarks(raw)


# ---------------------------------------------------------------------
# CODEBOOK (Vector Quantization) - converts continuous features into
# the discrete observation symbols required by the ORIGINAL HMM.
# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# CODEBOOK (Vector Quantization) - converts continuous features into
# the discrete observation symbols required by the ORIGINAL HMM.
# ---------------------------------------------------------------------
class Codebook:
    def __init__(self, kmeans):
        self.kmeans = kmeans

    @property
    def n_symbols(self):
        return self.kmeans.n_clusters

    def quantize(self, feature_vec):
        """Return the discrete symbol id (nearest cluster) for one frame."""
        label = self.kmeans.predict(feature_vec.reshape(1, -1))[0]
        return int(label)

    def quantize_sequence(self, feature_seq):
        labels = self.kmeans.predict(np.array(feature_seq))
        return [int(l) for l in labels]

    def distances(self, feature_vec):
        """
        Distance of this feature to every cluster center - useful for
        directly VISUALIZING Problem 1 (how close/ambiguous two gesture
        clusters are to each other).
        """
        centers = self.kmeans.cluster_centers_
        d = np.linalg.norm(
            centers - feature_vec.reshape(1, -1),
            axis=1
        )
        return d

    def save(self, path):
        """Save the K-Means codebook using joblib."""
        joblib.dump(self.kmeans, path)

    @staticmethod
    def load(path):
        """Load the K-Means codebook using joblib."""
        kmeans = joblib.load(path)
        return Codebook(kmeans)


# FIXED implementation in utils.py:
def list_dataset_letters(dataset_dir="dataset"):
    return sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith(".")
    ])
    
def load_letter_samples(letter, dataset_dir="dataset"):
    """Load all recorded .npy landmark-feature sequences for one letter."""
    folder = os.path.join(dataset_dir, letter)
    sequences = []
    if not os.path.isdir(folder):
        return sequences
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".npy"):
            sequences.append(np.load(os.path.join(folder, fname)))
    return sequences
