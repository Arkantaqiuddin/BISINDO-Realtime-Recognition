# BISINDO Sign Recognition

Aplikasi web untuk mengenali 26 huruf alfabet Bahasa Isyarat Indonesia (BISINDO) secara real-time dari webcam atau gambar yang diunggah. Sistem menggunakan landmark tangan MediaPipe, 206 fitur geometris, dan model XGBoost.

![Contoh landmark BISINDO](results/sample_landmark_bisindo.png)

## Fitur

- Pengenalan huruf A-Z dari webcam secara real-time melalui WebSocket.
- Prediksi dari berkas gambar (`JPG`, `PNG`, `WebP`, dan `BMP`).
- Deteksi hingga dua tangan dengan MediaPipe Hands.
- Menampilkan confidence, lima kandidat prediksi teratas, dan latency inferensi.
- Halaman antarmuka untuk menyusun hasil prediksi menjadi kalimat.

## Hasil model

Evaluasi pada 1.910 sampel validasi menghasilkan hasil berikut.

| Model | Accuracy |
| --- | ---: |
| XGBoost | 98,17% |
| Random Forest | 98,06% |

Model XGBoost digunakan sebagai model bawaan aplikasi. Rincian evaluasi tersedia di [results/classification_report_comparison.txt](results/classification_report_comparison.txt).

## Teknologi

- Python, Flask, dan Flask-SocketIO
- MediaPipe Hands
- XGBoost dan scikit-learn
- OpenCV, NumPy, dan Pillow

## Menjalankan aplikasi

Prasyarat: Python 3.10-3.12 dan webcam (untuk mode real-time).

```powershell
git clone https://github.com/<username>/bisindo-sign-recognition.git
cd bisindo-sign-recognition
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python web\app.py
```

Buka `http://localhost:5000` di browser. Izinkan akses kamera saat diminta. Mode unggah gambar tersedia di `http://localhost:5000/upload`.

## Struktur proyek

```text
.
├── data/           # Petunjuk data; data besar tidak diikutkan ke Git
├── mediapipe/      # Model hand landmarker untuk prediksi gambar di server
├── models/         # Model XGBoost dan artefak preprocessing
├── notebooks/      # Tahapan CRISP-DM dan eksperimen
├── results/        # Visualisasi dan laporan evaluasi
├── scratch/        # Pipeline pelatihan dan evaluasi
├── src/            # Feature engineering landmark
└── web/            # Aplikasi Flask dan antarmuka web
```

## Melatih ulang model

1. Siapkan dataset sesuai petunjuk di [data/README.md](data/README.md).
2. Aktifkan environment dan pasang dependensi dari `requirements.txt`.
3. Jalankan:

   ```powershell
   python scratch\train_and_eval.py
   ```

Pipeline akan menghasilkan ulang scaler, label encoder, model XGBoost, dan artefak evaluasi.

## Catatan artefak besar

Dataset mentah, data preprocessing, dan `models/bisindo_rf.joblib` tidak diikutkan ke Git. Berkas Random Forest berukuran sekitar 228 MB, melampaui batas 100 MB GitHub. Gunakan Git LFS bila model tersebut ingin dipublikasikan, atau latih ulang modelnya dari notebook/pipeline.

## Batasan

Model mengenali alfabet BISINDO statis A-Z. Akurasi pada penggunaan nyata dapat dipengaruhi pencahayaan, sudut kamera, jarak tangan, dan perbedaan pose dari data pelatihan.
