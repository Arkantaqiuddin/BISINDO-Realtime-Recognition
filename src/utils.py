"""
utils.py — Modul Utility untuk BISINDO v2 Integrated
====================================================
Feature engineering dari raw landmark (126 fitur: 2 tangan × 21 landmark × 3 koordinat)
menjadi fitur yang lebih informatif (206 fitur total).

Format CSV landmark:
  h0_lm0_x, h0_lm0_y, h0_lm0_z, ..., h0_lm20_z,  (63 kolom = tangan 0)
  h1_lm0_x, h1_lm0_y, h1_lm0_z, ..., h1_lm20_z,  (63 kolom = tangan 1)
  label                                             (1 kolom)

Fitur per tangan (103):
  1. Koordinat ternormalisasi relatif wrist, scale-invariant: 63 fitur
  2. Sudut sendi jari: 15 fitur
  3. Jarak antar landmark kunci: 20 fitur
  4. Rasio curl jari: 5 fitur
  Total per tangan: 103
  Total 2 tangan: 206
"""

import numpy as np

# ─── Konstanta ─────────────────────────────────────────────────
N_LANDMARKS = 21
N_COORDS    = 3   # x, y, z
N_RAW_PER_HAND = N_LANDMARKS * N_COORDS  # 63

FINGER_TIPS = [4, 8, 12, 16, 20]

FINGER_CHAINS = {
    'thumb':  [0, 1, 2, 3, 4],
    'index':  [0, 5, 6, 7, 8],
    'middle': [0, 9, 10, 11, 12],
    'ring':   [0, 13, 14, 15, 16],
    'pinky':  [0, 17, 18, 19, 20],
}

ANGLE_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),       # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),       # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12), # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Pinky
]

DISTANCE_PAIRS = [
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 12), (8, 16), (8, 20),
    (12, 16), (12, 20),
    (16, 20),
    (4, 5), (4, 9), (4, 13), (4, 17),
    (5, 17),
]

# Label mapping: index 0-25 -> huruf A-Z
LABEL_MAP = {i: chr(ord('A') + i) for i in range(26)}
LABEL_MAP_INV = {v: k for k, v in LABEL_MAP.items()}
# ───────────────────────────────────────────────────────────────


def _compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Hitung sudut (radian) antara vektor BA dan BC."""
    ba = a - b
    bc = c - b
    dot = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba) + 1e-8
    norm_bc = np.linalg.norm(bc) + 1e-8
    cos_angle = np.clip(dot / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.arccos(cos_angle))


def get_n_features() -> int:
    """Jumlah fitur per tangan setelah engineering."""
    return (N_LANDMARKS * N_COORDS) + len(ANGLE_TRIPLETS) + len(DISTANCE_PAIRS) + 5


def get_n_features_bisindo() -> int:
    """Jumlah fitur total untuk 2 tangan."""
    return get_n_features() * 2


def engineer_features_single(landmarks: np.ndarray) -> np.ndarray:
    """
    Feature engineering dari 21 landmark (shape 21×3) menjadi 103 fitur.
    """
    if landmarks.ndim == 1:
        if landmarks.shape[0] == 0 or landmarks.shape[0] < N_LANDMARKS * N_COORDS:
            return np.zeros(get_n_features(), dtype=np.float32)
        landmarks = landmarks.reshape(N_LANDMARKS, N_COORDS)

    n_feat = get_n_features()

    if np.all(landmarks == 0):
        return np.zeros(n_feat, dtype=np.float32)

    features = []

    # 1. Normalisasi posisi (relatif wrist)
    wrist = landmarks[0].copy()
    normalized = landmarks - wrist

    # 2. Normalisasi skala
    distances_from_wrist = np.linalg.norm(normalized, axis=1)
    max_dist = np.max(distances_from_wrist) + 1e-8
    normalized = normalized / max_dist

    features.extend(normalized.flatten().tolist())  # 63 fitur

    # 3. Sudut sendi (15 fitur)
    for (a, b, c) in ANGLE_TRIPLETS:
        angle = _compute_angle(landmarks[a], landmarks[b], landmarks[c])
        features.append(angle / np.pi)

    # 4. Jarak antar landmark (20 fitur)
    for (i, j) in DISTANCE_PAIRS:
        dist = np.linalg.norm(landmarks[i] - landmarks[j]) / max_dist
        features.append(dist)

    # 5. Rasio curl jari (5 fitur)
    for finger_name, chain in FINGER_CHAINS.items():
        tip_to_base = np.linalg.norm(landmarks[chain[-1]] - landmarks[chain[0]])
        chain_length = sum(
            np.linalg.norm(landmarks[chain[k + 1]] - landmarks[chain[k]])
            for k in range(len(chain) - 1)
        )
        features.append(tip_to_base / (chain_length + 1e-8))

    return np.array(features, dtype=np.float32)


def engineer_features_from_row(row_126: np.ndarray) -> np.ndarray:
    """
    Parse satu baris CSV (126 fitur raw) menjadi 206 fitur engineered.
    row_126: array of 126 values [h0_lm0_x..h0_lm20_z, h1_lm0_x..h1_lm20_z]
    """
    h0_raw = row_126[:N_RAW_PER_HAND]  # 63 values -> tangan 0
    h1_raw = row_126[N_RAW_PER_HAND:]  # 63 values -> tangan 1

    h0_landmarks = h0_raw.reshape(N_LANDMARKS, N_COORDS)
    h1_landmarks = h1_raw.reshape(N_LANDMARKS, N_COORDS)

    h0_feat = engineer_features_single(h0_landmarks)
    h1_feat = engineer_features_single(h1_landmarks)

    return np.concatenate([h0_feat, h1_feat])


def engineer_features_multi(hands_data: list) -> np.ndarray:
    """
    Untuk realtime: gabungkan fitur dari list tangan yang terdeteksi MediaPipe.
    hands_data: [{'label': 'Left'/'Right', 'keypoints': np.array(21,3)}, ...]
    Output: [Right features (103)] + [Left features (103)] = 206
    """
    n_single = get_n_features()
    right_feat = np.zeros(n_single, dtype=np.float32)
    left_feat = np.zeros(n_single, dtype=np.float32)

    for hand in hands_data:
        label = hand.get('label')
        kp = hand.get('keypoints')
        if label == 'Right':
            right_feat = engineer_features_single(kp)
        elif label == 'Left':
            left_feat = engineer_features_single(kp)

    return np.concatenate([right_feat, left_feat])
