# Prediksi Keberhasilan Telemarketing Deposito Berjangka

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi peluang nasabah berlangganan deposito berjangka pada kampanye *telemarketing* perbankan. Proyek ini menerapkan pendekatan klasifikasi *imbalanced data* menggunakan algoritma **Random Forest** yang dikombinasikan dengan teknik *oversampling* **SMOTE** dan **Hyperparameter Tuning** (mengikuti kerangka kerja CRISP-DM).

🔗 **Live Demo Aplikasi:** [https://fp-dm-a-11-deposit-prediction.streamlit.app/](https://fp-dm-a-11-deposit-prediction.streamlit.app/)

---

## 📋 Fitur Utama Aplikasi

Aplikasi ini terbagi ke dalam tiga tab navigasi utama:

1. **Exploratory Data Analysis (EDA)**
   - Ringkasan profil dataset mentah (`41.188` observasi, `21` kolom, rasio ketidakseimbangan `7,88 : 1`).
   - Visualisasi interaktif distribusi kelas target (`No`: 88,73% vs `Yes`: 11,27%).
   - Eksplorasi fitur kategorikal & kelompok usia berdasarkan rasio konversi.
   - Eksplorasi fitur numerik dengan ringkasan statistik otomatis (Rata-rata & Median) serta penyaringan *outlier* ekstrem.

2. **Komparasi Skenario & Evaluasi Model**
   - Tabel rekapitulasi metrik performa (`Train/Test Accuracy`, `F1-Score`, `F1 Gap`, `Precision`, `Recall`, dan `ROC-AUC`) untuk 4 skenario pemodelan (*Normal*, *SMOTE*, *Random Undersampling*, dan *SMOTE + Tuned*).
   - Grafik perbandingan *Train F1*, *Test F1*, dan *ROC-AUC* untuk memantau mitigasi *overfitting*.
   - Perbandingan multi-kurva ROC antar skenario.
   - *Confusion Matrix* dinamis per skenario model.
   - Peringkat *Top 15 Fitur Paling Berpengaruh* (*Gini Importance*) pada model final.

3. **Simulasi Prediksi & Threshold Tuning**
   - **Optimasi Probability Threshold:** *Slider* interaktif (`0.10` – `0.90`) untuk mensimulasikan dampak perubahan ambang batas terhadap ketepatan panggilan (*Precision*), cakupan nasabah potensial (*Recall*), serta estimasi jumlah nasabah yang ditelepon.
   - **Simulasi Prediksi Profil Nasabah:** Formulir interaktif berbasis skala nilai asli (profil demografis, strategi komunikasi, dan indikator makroekonomi) lengkap dengan visualisasi *gauge chart* probabilitas serta rekomendasi tindakan operasional.

---

## 📁 Struktur Direktori Proyek

```text
FINAL PROJECT/
├── app.py                      # Script utama antarmuka dan logika aplikasi Streamlit
├── best_rf_smote.pkl           # Model final terlatih (Random Forest + SMOTE + Tuned)
├── FP-DM-A-11-DATASET.csv      # Dataset mentah Bank Marketing (41.188 baris, 21 kolom)
├── hasil_perbandingan.csv      # Rekapitulasi metrik evaluasi Skenario 1 - 4
├── requirements.txt            # Daftar pustaka Python dan versi dependensi
├── streamlit_artifacts.pkl     # Artefak pendukung (data uji, kurva ROC, confusion matrix, feature importance)
└── README.md                   # Dokumentasi proyek
📊 Informasi Dataset
Dataset: Bank Marketing Dataset (FP-DM-A-11-DATASET.csv) — UCI Machine Learning Repository

Jumlah Observasi: 41.188 nasabah

Jumlah Fitur: 20 fitur prediktor + 1 variabel target (y)

Catatan Preprocessing: Fitur duration dihapus sebelum pelatihan model untuk mencegah data leakage, serta dilakukan feature engineering (seperti pengelompokan usia age_group dan indikator kontak sebelumnya is_previously_contacted).

🚀 Cara Menjalankan di Lokal (Local Setup)
Clone repositori ini

Bash
git clone <url-repositori-anda>
cd "FINAL PROJECT"
Buat dan aktifkan virtual environment (opsional namun disarankan)

Bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
Install seluruh dependensi

Bash
pip install -r requirements.txt
Jalankan aplikasi Streamlit

Bash
streamlit run app.py
Buka browser dan akses alamat lokal yang muncul (umumnya http://localhost:8501).

🛠️ Teknologi & Pustaka Utama
Bahasa Pemrograman: Python 3

Web Framework: Streamlit

Visualisasi Data: Plotly

Machine Learning & Preprocessing: Scikit-learn (1.6.1), Imbalanced-learn (SMOTE), Joblib

Manipulasi Data: Pandas, NumPy
