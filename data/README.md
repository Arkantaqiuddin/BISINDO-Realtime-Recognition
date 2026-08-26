# Data

Folder data mentah, landmark, dan array hasil preprocessing tidak disertakan dalam repositori agar ukuran repository tetap kecil dan sumber data tetap dapat dikelola secara terpisah.

Struktur yang diharapkan untuk menjalankan ulang proses pelatihan:

```text
data/
├── dataset/          # Gambar alfabet BISINDO A-Z
├── landmark/         # landmarks_train.csv dan landmarks_val.csv
└── preprocessed/     # Dibuat oleh pipeline pelatihan
```

Notebook `notebooks/2_Data_Understanding.ipynb` mendokumentasikan penggunaan dataset landmark BISINDO yang bersumber dari Kaggle. Setelah data disiapkan, jalankan pipeline pada `scratch/train_and_eval.py` untuk membuat model dan artefak preprocessing baru.
