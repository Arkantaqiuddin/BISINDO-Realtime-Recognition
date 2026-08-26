"""
app.py — Flask + SocketIO Server untuk BISINDO Real-Time
=========================================================
Server backend yang menerima landmark tangan dari browser,
melakukan feature engineering dan prediksi menggunakan XGBoost.

Jalankan:
    cd web
    python app.py

Akses di browser:
    http://localhost:5000
"""

import sys
import json
import base64
import numpy as np
from pathlib import Path
from time import time as timer
from io import BytesIO

import cv2
import mediapipe as mp
import xgboost as xgb
import joblib
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from PIL import Image

# ─── Path ─────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

sys.path.insert(0, str(PROJECT_DIR / "src"))
from utils import engineer_features_multi, get_n_features_bisindo

# ─── Flask App ────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "bisindo-xgboost-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ─── Load Model ──────────────────────────────────────────────
print("=" * 55)
print("  BISINDO Multi-Model — Web Server")
print("=" * 55)

print("\n  Memuat model...")
model_xgb = xgb.XGBClassifier()
model_xgb.load_model(str(MODEL_DIR / "xgboost_bisindo.json"))
print("  [+] XGBoost model dimuat")

models = {
    "xgboost": model_xgb,
}

# Random Forest is optional because its serialized artifact is too large for a
# regular GitHub repository. The application remains fully usable with XGBoost.
rf_model_path = MODEL_DIR / "bisindo_rf.joblib"
if rf_model_path.exists():
    models["random_forest"] = joblib.load(rf_model_path)
    print("  [+] Random Forest model dimuat")
else:
    print("  [i] Random Forest tidak ditemukan; menggunakan XGBoost saja")

scaler = joblib.load(MODEL_DIR / "scaler.joblib")
print("  [+] Scaler dimuat")

# Label map for display
LABEL_MAP = {i: chr(ord('A') + i) for i in range(26)}

le = joblib.load(MODEL_DIR / "label_encoder.joblib")
class_names = [LABEL_MAP.get(int(c), str(c)) for c in le.classes_]
print(f"  [+] Label encoder dimuat ({len(class_names)} kelas)")

print(f"\n  Model siap! Kelas: {class_names}")
print("=" * 55)

# ─── MediaPipe Hands (server-side tasks API, untuk upload gambar) ───
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(PROJECT_DIR / "mediapipe" / "hand_landmarker.task")),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)
hands_detector = HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

def draw_landmarks_cv2(img, landmarks):
    h, w, _ = img.shape
    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(img, pt1, pt2, (241, 102, 99), 3) # Indigo (BGR)
            
    # Draw points
    for lm in landmarks:
        pt = (int(lm.x * w), int(lm.y * h))
        cv2.circle(img, pt, 5, (212, 182, 6), -1) # Cyan (BGR)
        cv2.circle(img, pt, 5, (255, 255, 255), 1)

print("  [+] MediaPipe Hands (server-side) siap")

# Batas ukuran upload: 10 MB
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Routes ──────────────────────────────────────────────────
@app.route("/")
def index():
    """Halaman utama."""
    return render_template("index.html")


@app.route("/upload")
def upload_page():
    """Halaman upload gambar."""
    return render_template("upload.html")


@app.route("/predict-image", methods=["POST"])
def predict_image():
    """
    Menerima upload gambar, deteksi tangan dengan MediaPipe,
    lalu prediksi huruf BISINDO.
    """
    try:
        t_start = timer()

        # ── Validasi file ────────────────────────────────────
        if 'image' not in request.files:
            return jsonify({"error": "Tidak ada file yang dikirim."}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Tidak ada file yang dipilih."}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Format file tidak didukung. Gunakan JPG, PNG, atau WebP."}), 400

        # ── Baca gambar ──────────────────────────────────────
        file_bytes = file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"error": "Gagal membaca file gambar."}), 400

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # ── Deteksi tangan dengan MediaPipe ──────────────────
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        results = hands_detector.detect(mp_image)

        if not results.hand_landmarks or len(results.hand_landmarks) == 0:
            # Gambar overlay tetap dikirim (tanpa landmark)
            _, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            img_b64 = base64.b64encode(buf).decode('utf-8')
            return jsonify({
                "error": "Tidak ada tangan yang terdeteksi pada gambar. Coba gunakan gambar dengan tangan yang terlihat jelas.",
                "image": img_b64,
                "n_hands": 0
            }), 200

        # ── Gambar landmark di atas gambar ───────────────────
        annotated_img = img_bgr.copy()
        for hand_lms in results.hand_landmarks:
            draw_landmarks_cv2(annotated_img, hand_lms)

        # Encode annotated image ke base64
        _, buf = cv2.imencode('.jpg', annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        annotated_b64 = base64.b64encode(buf).decode('utf-8')

        # ── Konversi landmark ke format utils ────────────────
        hands_data = []
        for i, hand_lms in enumerate(results.hand_landmarks):
            # Tentukan label tangan
            hand_label = "Right"  # default
            if results.handedness and i < len(results.handedness):
                hand_label = results.handedness[i][0].category_name

            kp = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms],
                dtype=np.float32
            )
            hands_data.append({"label": hand_label, "keypoints": kp})

        # ── Feature engineering ──────────────────────────────
        features = engineer_features_multi(hands_data)
        features_scaled = scaler.transform(features.reshape(1, -1))

        # ── Pilih model ──────────────────────────────────────
        model_name = request.form.get("model", "xgboost")
        active_model = models.get(model_name, model_xgb)

        # ── Prediksi ─────────────────────────────────────────
        proba = active_model.predict_proba(features_scaled)[0]
        pred_idx = int(np.argmax(proba))
        confidence = float(proba[pred_idx])

        pred_idx_inv = le.inverse_transform([pred_idx])[0]
        pred_letter = LABEL_MAP.get(int(pred_idx_inv), str(pred_idx_inv))

        # Top 5
        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = []
        for idx in top5_idx:
            letter_idx_inv = le.inverse_transform([idx])[0]
            letter = LABEL_MAP.get(int(letter_idx_inv), str(letter_idx_inv))
            top5.append({"letter": str(letter), "confidence": round(float(proba[idx]), 4)})

        t_elapsed = (timer() - t_start) * 1000  # ms

        return jsonify({
            "letter": str(pred_letter),
            "confidence": round(confidence, 4),
            "top5": top5,
            "inference_ms": round(t_elapsed, 2),
            "n_hands": len(hands_data),
            "model_used": model_name,
            "image": annotated_b64
        })

    except Exception as e:
        print(f"  [ERROR] Image prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Terjadi kesalahan: {str(e)}"}), 500


# ─── SocketIO Events ────────────────────────────────────────
@socketio.on("connect")
def handle_connect():
    """Client connected."""
    print("  [WS] Client terhubung")
    emit("server_ready", {"classes": class_names, "n_features": get_n_features_bisindo()})


@socketio.on("disconnect")
def handle_disconnect():
    """Client disconnected."""
    print("  [WS] Client terputus")


@socketio.on("predict")
def handle_predict(data):
    """
    Menerima landmark tangan dari client dan mengembalikan prediksi.

    data format:
    {
        "model": "xgboost" atau "random_forest",
        "hands": [
            {
                "label": "Right" atau "Left",
                "landmarks": [[x, y, z], ...] (21 landmarks)
            },
            ...
        ]
    }
    """
    try:
        t_start = timer()

        hands = data.get("hands", [])
        if not hands:
            emit("prediction", {"letter": "?", "confidence": 0, "details": {}})
            return

        # Konversi ke format yang diharapkan utils.py
        hands_data = []
        for hand in hands:
            label = hand.get("label", "Right")
            landmarks = hand.get("landmarks", [])
            if len(landmarks) == 21:
                kp = np.array(landmarks, dtype=np.float32)
                hands_data.append({"label": label, "keypoints": kp})

        if not hands_data:
            emit("prediction", {"letter": "?", "confidence": 0, "details": {}})
            return

        # Feature engineering
        features = engineer_features_multi(hands_data)
        features_scaled = scaler.transform(features.reshape(1, -1))

        # Pilih model berdasarkan request client (default: xgboost)
        model_name = data.get("model", "xgboost")
        active_model = models.get(model_name, model_xgb)

        # Prediksi
        proba = active_model.predict_proba(features_scaled)[0]
        pred_idx = int(np.argmax(proba))
        confidence = float(proba[pred_idx])

        # Inverse transform untuk mendapatkan huruf (A-Z)
        pred_idx_inv = le.inverse_transform([pred_idx])[0]
        pred_letter = LABEL_MAP.get(int(pred_idx_inv), str(pred_idx_inv))

        # Top 5 prediksi
        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = []
        for idx in top5_idx:
            letter_idx_inv = le.inverse_transform([idx])[0]
            letter = LABEL_MAP.get(int(letter_idx_inv), str(letter_idx_inv))
            top5.append({"letter": str(letter), "confidence": round(float(proba[idx]), 4)})

        t_elapsed = (timer() - t_start) * 1000  # ms

        result = {
            "letter": str(pred_letter),
            "confidence": round(confidence, 4),
            "top5": top5,
            "inference_ms": round(t_elapsed, 2),
            "n_hands": len(hands_data),
            "model_used": model_name
        }

        emit("prediction", result)

    except Exception as e:
        print(f"  [ERROR] Prediction error: {e}")
        emit("prediction", {"letter": "?", "confidence": 0, "error": str(e)})


# ─── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  [WEB] Server berjalan di http://0.0.0.0:{port}")
    print("  Tekan Ctrl+C untuk menghentikan\n")
    socketio.run(app, host="0.0.0.0", port=port, debug=False, allow_unsafe_werkzeug=True)
