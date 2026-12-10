# NetraFlow — AI Network Intrusion Detection (DDoS)

Deteksi DDoS berbasis Random Forest dengan fitur kompatibel **CICFlowMeter**, plus
evaluasi optional berbasis LLM (Mistral). Dua versi model:

| | V1 (baseline) | V2 (utama) |
|---|---|---|
| Fitur | 7 | **21** (7 V1 + rate, IAT, flag TCP, statistik panjang paket) |
| Data latih | 1 capture (Friday-DDoS) | 8 capture CICIDS2017 (DDoS + benign lintas hari) |
| Hyperparameter | tetap | pencarian bertahap (5 + 16 eksperimen, tercatat) |
| Validasi | 1 fold internal | fold identik **+** CIC-DDoS2019 + capture PCAP |

Kelas yang didukung: **BENIGN vs DDoS saja**. Serangan lain (PortScan, DoS Hulk,
Bot, Web Attack, …) **dibuang eksplisit** dari data latih — tidak pernah dilabeli BENIGN.

---

## Struktur folder

```
C:\Ai Oi\
├── scripts\                  Semua kode, dipisah per versi
│   ├── v1\                    Model V1 (baseline, 7 fitur)
│   │   ├── train_rf.py / predict_rf.py / dashboard.py
│   │   ├── flow_extractor.py            PCAP → fitur flow (V1)
│   │   └── diagnose_v1.py               diagnosis masalah V1
│   ├── v2\                    Model V2 (utama, 21 fitur)
│   │   ├── train_rf_v2.py               pelatihan + pencarian hyperparameter
│   │   ├── predict_rf_v2.py             uji dari CSV / PCAP
│   │   ├── dashboard_v2.py              antarmuka Streamlit (CSV + PCAP)
│   │   ├── flow_extractor_v2.py         ekstraktor 21 fitur CICFlowMeter
│   │   ├── test_flow_extractor_v2.py    53 unit test extractor
│   │   ├── evaluate_v2_external.py      uji eksternal (CIC-DDoS2019 + PCAP)
│   │   ├── make_charts_v2.py            chart perbandingan V1 vs V2
│   │   └── rf_v2_common.py              metrik + transform (dipakai bersama)
│   └── mistral\               Mistral (opsional, Python 3.13)
│       ├── run_nids.py / evaluate.py
├── datasets\                 Data (CICIDS2017 parquet, CIC-DDoS2019 CSV)
├── captures\                 File PCAP/PCAPNG
├── outputs\                  CSV hasil ekstraksi flow
├── models\                   random_forest.joblib (V1) + random_forest_v2.joblib
│                             + metadata JSON (fitur, median, hyperparameter)
├── rf_results\               Hasil internal V1
├── rf_external_results\      Hasil eksternal V1
├── rf_v2_results\            Hasil V2: summary, metrik, chart, log training
├── evaluation_results\       Hasil evaluasi Mistral
├── requirements.txt          Dependensi Mistral (opsional)
├── requirements-rf.txt       Dependensi pipeline RF
└── README.md
```

---

## Lingkungan

* **Pipeline RF (V1 & V2):** Python 3.14 (system) — scikit-learn 1.9.1, pandas,
  numpy, pyarrow, scapy, streamlit, matplotlib, joblib.
* **Mistral (opsional):** Python 3.13 (`...\Python313\python.exe`) — torch 2.11.0+cu128,
  transformers. **Jangan** instal ulang PyTorch/CUDA.

```powershell
python -m pip install -r requirements-rf.txt
```

---

## Cara menjalankan

Semua perintah dijalankan dari `C:\Ai Oi`.

### 1. Latih model V2

```powershell
python scripts\train_rf_v2.py
```

* Membaca `datasets\*.parquet` (CICIDS2017).
* Mereproduksi split V1 persis → kedua model dinilai pada **baris uji identik**.
* Stage A: `n_estimators` ∈ {50,100,200,300,500}; Stage B: 16 kandidat
  (max_depth, min_samples_split/leaf, max_features, class_weight) —
  semua terekam di `rf_v2_results\experiment_results.csv`.
* Menulis `models\random_forest_v2.joblib`, `models\rf_v2_metadata.json`,
  `rf_v2_results\summary_v2.txt`.
* Log real-time: `rf_v2_results\train_log.txt`.

### 2. Evaluasi eksternal (setelah training)

```powershell
python scripts\evaluate_v2_external.py     # CIC-DDoS2019 per subtipe + PCAP
python scripts\make_charts_v2.py           # chart V1 vs V2 → rf_v2_results\charts\
```

### 3. Prediksi dari data sendiri

```powershell
# CSV format CICFlowMeter (21 kolom fitur, Label opsional)
python scripts\predict_rf_v2.py --csv "datasets\some_capture.csv"

# Langsung dari capture (PCAP/PCAPNG) — ekstraksi lokal dengan Scapy
python scripts\predict_rf_v2.py --pcap "captures\my_capture.pcapng"
```

### 4. Dashboard

```powershell
python -m streamlit run scripts\dashboard_v2.py      # V2 (CSV + PCAP, bandingkan V1)
python -m streamlit run scripts\dashboard.py         # V1 (lama, tetap berfungsi)
```

### 5. Ekstraksi fitur saja

```powershell
python scripts\flow_extractor_v2.py "captures\traffic.pcapng" -o outputs\flows.csv
python scripts\test_flow_extractor_v2.py             # 53 unit test spesifikasi CICFlowMeter
```

### 6. Mistral (opsional, tidak mengganggu RF)

```powershell
# gunakan Python 3.13 yang memiliki torch
C:\Users\Pongo\AppData\Local\Programs\Python\Python313\python.exe scripts\run_nids.py --file flows.jsonl
```

---

## Aturan data (dipatuhi semua skrip)

1. **Sumber tepercaya:** CICIDS2017 (mirror HuggingFace `bvsam/cic-ids-2017`,
   parquet dari CSV resmi UNB) dan CIC-DDoS2019 (`baalajimaestro/CICDDoS2019`).
   Integritas diverifikasi: jumlah baris/label cocok dengan artefak V1.
2. **Label asli dipertahankan.** Traffic tanpa label tidak pernah dianggap BENIGN.
3. **Serangan tak didukung dibuang** (dihitung & dicatat, bukan direlabel).
4. **Tidak ada fitur identitas:** IP, port, timestamp, Flow ID bukan fitur.
5. **Set uji eksternal tidak pernah dipakai latih/tuning.** Set uji internal V1
   (45.146 baris) dan seluruh capture Senin (529.466 baris) ditahan dari pelatihan;
   88.033 baris kembar dengan set uji dihapus dari data latih.
6. **Semua eksperimen tercatat** di `rf_v2_results\experiment_results.csv`,
   seed 42, paralel CPU (`n_jobs=-1`).
7. Transform inference **identik** dengan training: infinite → NaN → median
   training (tersimpan di metadata), nilai negatif di-clip ke 0.

## Batasan

* Kelas biner BENIGN/DDoS; serangan lain di luar cakupan (deteksi mereka bukan TP).
* Skor = probabilitas vote Random Forest, bukan confidence terkalibrasi.
* Prediksi DDoS = **alert**, bukan bukti pasti serangan.
* Capture PCAP hanya diproses offline (rekaman yang sah); tidak ada serangan live.
* CIC-DDoS2019 di-sub-sample reproducibly (200 baris/file/label, seed 42) demi RAM.
