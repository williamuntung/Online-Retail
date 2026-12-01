# Online Retail: Descriptive Analytics & Customer Churn Prediction

Analisis data transaksi ritel online dalam dua tahap: **analisis deskriptif** (kualitas data, RFM, produk, waktu, geografi, retur) dan **pemodelan prediktif churn** pelanggan dengan CatBoost. Tahap selanjutnya yang direncanakan adalah **prescriptive analytics** untuk strategi retensi.

## Ringkasan

| | |
|---|---|
| **Data** | Online Retail dataset (UCI): 541.909 baris transaksi, Des 2010 - Des 2011, pelanggan ritel/wholesale berbasis UK |
| **Tahap 1** | Data quality, RFM segmentation, analisis produk, waktu, geografi, dan retur |
| **Tahap 2** | Klasifikasi churn (tidak bertransaksi dalam 90 hari terakhir) |
| **Model final** | CatBoost (tuned) | ROC-AUC 0,73 pada data uji |
| **Tools** | Python, pandas, scikit-learn, CatBoost, XGBoost, LightGBM, SHAP, statsmodels |

## Tahap 1: Analisis Deskriptif

**Kualitas data**
- 25,16% baris tidak punya `CustomerID`, sehingga analisis level pelanggan hanya memakai sisanya.
- 5.268 baris duplikat dihapus. Transaksi dibedakan menjadi Normal, Cancellation, dan Adjustment, serta dilabeli sebagai produk atau non-produk (mis. postage, fee).

**Pelanggan**
- RFM dari 4.336 pelanggan, disegmentasi menjadi Champions, Loyal, New, Churned, dan Others.
- Top 20% pelanggan menyumbang **74,6%** revenue (Pareto).
- 65,27% pelanggan hanya membeli sekali.

**Produk**
- 850 dari 4.201 produk (20,2%) menyumbang 80% revenue.
- Regency Cakestand 3 Tier dan White Hanging Heart T-Light Holder masuk top 3 baik dari frekuensi maupun revenue.

**Waktu dan geografi**
- Revenue tertinggi pada hari Selasa dan Kamis, dan tidak ada transaksi tercatat pada hari Sabtu.
- UK mendominasi 91,6% transaksi. Pasar non-UK terbesar adalah Jerman, Prancis, dan Irlandia (EIRE).

**Retur**
- 13,15% invoice berstatus cancellation, dengan nilai revenue yang hilang sekitar 4,73% dari revenue kotor.

## Tahap 2: Prediksi Churn

**Pelabelan berbasis waktu (mencegah leakage)**
- Periode fitur: 1 Des 2010 - 9 Sep 2011. Periode hasil: 90 hari terakhir (11 Sep - 9 Des 2011).
- Churn = pelanggan di periode fitur yang tidak bertransaksi di periode hasil. Dari 3.380 pelanggan, 1.455 churn dan 1.925 tidak churn.

**Fitur:** Recency, Frequency, Monetary, Tenure, AvgBasketSize, NumUniqueProducts, AvgOrderValue, CancelRate, dan Country.

**Pemodelan**
1. Split 80/20 stratified (2.704 latih, 676 uji).
2. Baseline XGBoost, LightGBM, dan CatBoost dengan penanganan imbalance.
3. CatBoost terbaik, lalu tuning bertahap: `RandomizedSearchCV` (50 kandidat, 5-fold) dilanjutkan `GridSearchCV`, dengan metrik ROC-AUC.
4. Threshold tuning dengan Precision-Recall curve, lalu interpretasi dengan feature importance dan SHAP.

**Hasil pada data uji (676 pelanggan)**

| Skenario | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|
| Threshold default (0,5) | 0,58 | 0,73 | 0,65 |
| Threshold F1 maksimum (0,259) | 0,52 | **0,95** | **0,67** |

Pada threshold 0,259, 276 dari 291 pelanggan churn terdeteksi, dengan konsekuensi banyak pelanggan non-churn ikut ditandai (recall kelas non-churn 35%). ROC-AUC data uji: **0,731**.

**Fitur paling berpengaruh:** `Frequency` (terbesar), diikuti `Recency`, `Monetary`, dan `NumUniqueProducts`.

**Output:** setiap pelanggan diberi `churn_probability` dan `risk_tier` (Low / Medium / High), dan model disimpan sebagai `churn_model.pkl`.

## Keterbatasan

- Data hanya 3.380 pelanggan dengan satu periode pengamatan, sehingga hasil bisa berubah pada periode lain.
- Threshold dipilih dari data uji yang sama dengan evaluasi, jadi metrik sedikit optimistis.
- Pelanggan tanpa `CustomerID` (25%) tidak ikut dimodelkan.
- Definisi churn 90 hari bersifat asumsi dan perlu disesuaikan dengan siklus bisnis.

## Rencana Pengembangan

- **Predictive:** membandingkan lebih banyak metode (mis. logistic regression sebagai baseline, survival analysis, model berbasis sequence) dan memakai validasi berbasis waktu.
- **Prescriptive:** menentukan tindakan retensi per risk tier (uplift modeling, estimasi manfaat vs biaya intervensi, optimasi alokasi anggaran retensi).

## Struktur dan Cara Menjalankan

```
├── online-retail-descriptive-n-predictive.ipynb
└── README.md
```

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost lightgbm catboost shap openpyxl
```

Notebook dijalankan di Kaggle dengan GPU. Untuk menjalankan di CPU, hapus parameter `device='cuda'` (XGBoost), `device='gpu'` (LightGBM), dan `task_type='GPU'` (CatBoost). Ubah juga path `pd.read_excel` ke lokasi file `Online Retail.xlsx` milikmu.
