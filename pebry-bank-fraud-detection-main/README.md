# Deteksi Penipuan Pembukaan Rekening Bank (BAF Base, Month 0-3)

Proyek MLOps (Tugas 1 & Minggu 3): Membangun model deteksi penipuan pembukaan rekening bank (*Bank Account Fraud*) dan menyajikannya sebagai REST API siap produksi di VPS Sumopod.

## 1. Metode yang Dipilih & Alasannya
- **Model Terpilih:** `HistGradientBoostingClassifier` (`class_weight="balanced"`, `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=True`), disimpan sebagai `models/fraud_hgb.joblib` (`model_name: fraud-hgb`, `model_version: 864c664497c1`).
- **Alasan Pemilihan:**
  1. **Performa terbaik pada metrik bisnis (TPR @ FPR <= 5%):** Mengungguli `LogisticRegression` (54,02%) dan `RandomForestClassifier` (51,58%) serta memiliki PR-AUC tertinggi (0,1514).
  2. **Native missing-value handling:** Dataset BAF memiliki *sentinel missing value* (`-1` / negatif) hingga ~71,8%; HGB menangani `NaN` secara native tanpa imputasi paksa.
  3. **Native categorical & kecepatan tinggi:** Mendukung fitur kategorikal secara langsung dan menghasilkan model `.joblib` ringkas (235 KB) berlatensi milidetik.

## 2. Pembagian Data Latih & Validasi
- **Dataset:** Bank Account Fraud (BAF) varian `Base`, subset `month` 0-3 (547.975 baris; 32 kolom; *fraud rate* 0,96%). Kolom `month` dan kolom konstan `device_fraud_count` dikeluarkan sehingga terdapat **29 fitur input** (24 numerik, 5 kategorikal).
- **Strategi Split (Temporal / Chronological Split):**
  - **Train (`month` 0-2):** 397.039 baris (3.896 fraud; 0,9813%).
  - **Validation (`month` 3):** 150.936 baris (1.392 fraud; 0,9222%).
- **Alasan:** Data transaksi bersifat kronologis. *Temporal split* mencegah *temporal data leakage* dan mensimulasikan skenario produksi nyata (melatih pada data historis bulan 0-2 untuk memprediksi pengajuan bulan ke-3).

## 3. Hasil Evaluasi pada Data Validasi (`month == 3`)
| Model | TPR @ FPR <= 5% | Actual FPR | Threshold | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline | 0,00% | 0,00% | 1,0000 | 0,5000 | 0,0092 |
| RandomForest (Balanced) | 51,58% | 4,99% | 0,7072 | 0,8998 | 0,1314 |
| LogisticRegression (Balanced) | 54,02% | 5,00% | 0,8512 | 0,9037 | 0,1356 |
| **HistGradientBoosting (`fraud-hgb`)** | **56,25%** | **4,98%** | **0,8265** | **0,9121** | **0,1514** |

- Pada batas FPR <= 5% (4,98%), `fraud-hgb` menangkap **783 dari 1.392** pengajuan penipuan (TP=783, FP=7.442, FN=609, TN=142.102).

## 4. Cara Menjalankan Notebook & Backend API
- **Notebook:** `notebooks/01_baf_fraud_modeling.ipynb` (otomatis mengunduh `Base.csv` via `kagglehub` jika belum ada di `data/`).
- **Backend API Live (VPS Sumopod):**
  - Swagger UI: `http://43.173.34.118/docs`
  - Endpoint: `POST http://43.173.34.118/predict`
  - Header Keamanan: `x-api-key: sumopod-mlops-week3-key`
  - Koleksi Postman: `docs/postman_collection.json`
