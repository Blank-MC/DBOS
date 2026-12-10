# NetraFlow Random Forest V2 — Laporan Akhir

Tanggal: 10 Desember 2026 · Lokasi proyek: `C:\Ai Oi` · Seed: 42 · scikit-learn 1.9.1

---

## 1. Masalah pada V1

Hasil diagnosis empiris (`scripts/v1/diagnose_v1.py` → `rf_v2_results/diagnosis.txt`):

| # | Masalah | Bukti |
|---|---|---|
| 1 | **Latih hanya pada 1 capture** (Friday-DDoS, 225.745 baris, 1 hari trafik) | `rf_results/summary.txt` — model tidak pernah melihat benign hari lain |
| 2 | **Hanya 7 fitur** — tidak ada informasi timing, laju, atau flag TCP | Flow WebDDoS berdurasi ±204 µs dengan payload 0 byte → ke-7 fitur = 0 → jatuh ke region BENIGN |
| 3 | **Gagal total pada capture WebDDoS** | 293/293 flow diprediksi BENIGN oleh V1 |
| 4 | **FPR tinggi pada trafik normal** | 1.818/529.903 benign Monday = **0,343%** alarm palsu |
| 5 | **Risiko kebocoran & duplikat** | 36,90% baris duplikat antar-capture; 1.871 vektor fitur berlabel ganda; 74.360 vektor muncul di >1 file |
| 6 | **Validasi internal saja** | 99,95% berasal dari fold capture yang sama dengan data latih → tidak mengukur generalisasi |
| 7 | **Baris invalid dibuang saat inferensi** | Tidak ada strategi penanganan NaN/inf yang konsisten latih–inferensi |

## 2. Sumber dataset

| Dataset | Sumber | Ukuran | Verifikasi integritas |
|---|---|---|---|
| **CICIDS2017** (8 capture, `machine_learning`) | Mirror HuggingFace `bvsam/cic-ids-2017` (parquet dari CSV resmi UNB; URL resmi `205.174.165.80` hanya menyajikan halaman HTML, tidak ada daftar file) | 268 MB, 2.830.743 baris | Jumlah baris & distribusi label **persis** cocok dengan artefak V1: Friday-DDoS = 225.745 baris (128.027 DDoS / 97.718 BENIGN) |
| **CIC-DDoS2019** (6 CSV: 01-12 & 03-11) | Mirror HuggingFace `baalajimaestro/CICDDoS2019` | 4,6 GB, 10.327.538 baris | Distribusi label dihitung per file; label asli dipertahankan |
| **CIC-DDoS-2019-WebDDoS.pcap** | Capture yang sudah ada di proyek | 830 KB, 3.104 paket → 362 flow | Tanpa label → hanya distribusi prediksi dilaporkan |
| WebDDoS berlabel | `01-12_UDPLag.csv` berisi **439 baris label `WebDDoS`** | — | Referensi terukur untuk kelas WebDDoS |

Aturan yang dipatuhi: label asli dipertahankan; **429.619 baris serangan tak didukung dibuang eksplisit** (DoS Hulk 231.073, PortScan 158.930, DoS GoldenEye, FTP/SSH-Patator, DoS slowloris/Slowhttptest, Bot, Web Attack ×3, Infiltration, Heartbleed) — tidak pernah dilabeli BENIGN; tidak ada trafik tak berlabel yang dianggap normal; data eksternal tidak pernah dipakai latih/tuning.

## 3. Peningkatan fitur (7 → 21)

14 fitur baru: `Flow Packets/s`, `Flow Bytes/s`, `SYN/ACK/RST/FIN Flag Count`, `Flow IAT Mean`, `Flow IAT Std`, `Packet Length Mean`, `Packet Length Std`, `Fwd Packets/s`, `Bwd Packets/s`, `Average Packet Size`, `Down/Up Ratio`.

Kualitas implementasi:

- Definisi diambil dari **source Java CICFlowMeter resmi** (`BasicFlow.java`, `FlowGenerator.java`, `Cmd.java`) dan diverifikasi terhadap kolom CSV CICIDS2017: timestamp mikrodetik, payload byte saja, `flowTimeout` 120.000.000 µs, `flowLengthStats` menghitung paket pertama 2× (97,77% baris cocok `(N+1)/N`), `Down/Up Ratio` pembagian bulat, flow ≤1 paket tidak diterbitkan, FIN/RST menutup flow.
- **53 unit test lulus** (`scripts/v2/test_flow_extractor_v2.py`) — termasuk durasi 0 (NaN/inf ala Java), timeout 120 s, arah flow, UDP, FIN maju/mundur, RST.
- Transform inference **identik** dengan latih: inf → NaN → median training (tersimpan di metadata), negatif di-clip ke 0.
- Fitur identitas (IP, port, timestamp, Flow ID) **tidak** menjadi fitur model.

## 4. Jumlah eksperimen

**21 eksperimen** (semua tercatat di `rf_v2_results/experiment_results.csv`), masing-masing dengan CV 5-fold terkelompok (group = vektor 21-fitur identik, agar duplikat tak pernah silang fold) → **105 fit model**:

- **Stage A — `n_estimators`** (5 eksperimen): 50, 100, 200, 300, 500
- **Stage B — random search** (16 kandidat): `max_depth` {None,10,16,20,30,40,50}, `min_samples_split` {2,5,10,20,50}, `min_samples_leaf` {1,2,4,8,16}, `max_features` {sqrt,0.5,0.7,None}, `class_weight` {balanced, balanced_subsample, None}
- Aturan pemilihan: **F1 makro tertinggi dalam toleransi 0,0001, lalu FPR terendah**
- Paralel CPU `n_jobs=-1`, seed 42, waktu Stage B 5.484 detik

## 5. Hyperparameter terbaik

```
n_estimators = 200, max_depth = 20, min_samples_split = 2,
min_samples_leaf = 4, max_features = 'sqrt', class_weight = None
```

CV makro-F1 terbaik: **0,999526** (FPR CV 0,000102). Stage A: F1 stabil 0,99944 di 200–300 pohon (500 pohon tidak menambah, jadi 200 terpilih).

## 6. Hasil training & validasi internal

Data latih: **659.497 baris** (557.079 BENIGN + 102.418 DDoS) dari 8 capture CICIDS2017; 88.033 baris kembar dengan set uji dihapus; BENIGN per capture dibatasi 80.000 (reproducible); Senin ditahan total. Waktu fit final: **107,8 detik**.

Set uji identik untuk V1 & V2 (tidak pernah disentuh latih/tuning):

**E1 — fold uji V1 (45.146 baris Friday-DDoS):**

| Metrik | V1 | V2 |
|---|---|---|
| Accuracy | 99,9535% | 99,9424% |
| Precision DDoS | 99,9844% | **99,9961%** |
| Recall DDoS | **99,9336%** | 99,9024% |
| F1 makro / weighted | 0,999526 / 0,999535 | 0,999414 / 0,999424 |
| FPR | 0,000205 (4 FP) | **0,000051 (1 FP)** |
| FNR | 0,000664 (17 FN) | 0,000976 (25 FN) |
| Specificity | 0,999795 | **0,999949** |
| ROC-AUC / PR-AUC | 0,999936 / 0,999946 | **0,999990 / 0,999993** |
| Confusion matrix | [[19536,4],[17,25589]] | [[19539,1],[25,25581]] |

**E2 — seluruh capture Monday, 529.466 benign (FPR):**

| | V1 | V2 |
|---|---|---|
| FPR | 0,003434 (**1.818 alarm palsu**) | **0,000234 (124 alarm palsu)** → **14,7× lebih rendah** |
| Specificity | 99,6566% | **99,9766%** |

Performa: latensi single-flow **rata-rata 8,70 ms** (median 8,57 ms, p95 10,45 ms) · throughput batch **187.257 flow/s**.

Fitur terpenting V2: `Bwd Packet Length Max` (0,163), `Average Packet Size` (0,113), `Total Length of Fwd Packets` (0,100), `Total Fwd Packets` (0,084), `Total Length of Bwd Packets` (0,084), `Packet Length Std` (0,079) …

## 7. Hasil validasi eksternal

### A. CIC-DDoS2019 (1.341.620 baris dianalisis, tidak pernah latih/tuning)

| Metrik | V1 | V2 |
|---|---|---|
| Accuracy | 4,2553% | 4,2551% |
| Recall DDoS (serangan terdeteksi) | 0,5382% | 0,5353% |
| Precision DDoS | 97,86% | **98,34%** |
| FPR | 0,3022% (152 FP) | **0,2326% (117 FP)** |
| ROC-AUC / PR-AUC | 0,6084 / 0,9705 | 0,5519 / 0,9717 |
| Confusion | [[50140,152],[1284378,6950]] | [[50175,117],[1284416,6912]] |

**Deteksi per subtipe (fraksi ter-flag DDoS):**

| Subtipe | n | V1 | V2 |
|---|---|---|---|
| Syn | 600.000 | 1,16% | 1,15% |
| DrDoS_UDP | 200.000 | 0% | 0% |
| Portmap | 177.197 | 0% | 0% |
| UDP | 111.819 | 0% | 0% |
| UDP-lag | 200.000 | 0% | 0% |
| UDPLag | 1.873 | 0% | 0% |
| WebDDoS | 439 | 0% | 0% |

**Penyebab (bukan bug) — shift distribusi terukur:**

| Fitur (median) | CICIDS2017 DDoS (latih) | CIC-DDoS2019 Syn (eksternal) |
|---|---|---|
| Flow Duration | 1.878.978 µs | **1 µs** |
| Total Backward Packets | 4 | **0** |
| Payload fwd/bwd | 26 / 11.601 byte | **0 / 0** |
| Flow Packets/s | 2,6 | **2.000.000** |

Serangan CIC-DDoS2019 berupa flow 1–2 paket tanpa payload dengan durasi mikrodetik — pola yang **tidak pernah ada** dalam data latih dan justru menyerupai benign 2-packet scan. Model mana pun yang hanya dilatih CICIDS2017 akan gagal di sini; ini masalah generalisasi kelas serangan, bukan kegagalan pipeline.

### B. Capture WebDDoS (tanpa label — hanya distribusi)

| | V1 | V2 |
|---|---|---|
| Flow ter-flag DDoS | 0/362 (0%) | 0/362 (0%) |
| Skor mean / p95 / max | 0,0000 / 0,0000 / 0,0000 | 0,0018 / 0,0050 / 0,0085 |

V2 memberi skor lebih tinggi (max 0,0085 vs 0,0000) tetapi belum melewati ambang 0,5. WebDDoS tetap tidak terdeteksi — konsisten dengan temuan akar masalah (flow nol-payload mikrodetik). Klaim TP/FP tidak dibuat karena capture ini tanpa label; referensi berlabel = 439 baris `WebDDoS` (0% terdeteksi kedua model).

### C. Uji lain
- `predict_rf_v2.py --csv 03-11_Portmap.csv`: 191.694 baris, FPR pada benign **0,169%** (8/4.734), baris Portmap dinilai *unsupported* (tidak direlabel).
- Capture PCAPNG normal Wireshark & PCAP SYN flood **tidak ditemukan** di mesin ini → tidak bisa dievaluasi (didokumentasikan, bukan dilewati diam-diam).

## 8. Perbandingan V1 vs V2

| Aspek | V1 | V2 |
|---|---|---|
| Fitur | 7 | **21** |
| Data latih | 1 capture (225.745) | **8 capture (659.497)** + anti-bocor 88.033 baris |
| Hyperparameter | tetap | **21 eksperimen tercatat** |
| FPR E1 (45k baris) | 0,000205 | **0,000051 (4× lebih rendah)** |
| FPR E2 (529k benign) | 0,003434 | **0,000234 (14,7× lebih rendah)** |
| Precision DDoS E1 | 99,9844% | **99,9961%** |
| ROC-AUC E1 | 0,999936 | **0,999990** |
| Recall DDoS E1 | 99,9336% | 99,9024% (−0,03 pt, trade-off 4× FPR) |
| Recall eksternal CIC-DDoS2019 | 0,54% | 0,54% (sama-sama gagal — lihat bagian 7) |
| Input | CSV | **CSV + PCAP/PCAPNG** |
| Dashboard | CSV saja | CSV + PCAP + perbandingan V1/V2 per flow |

Chart perbandingan: `rf_v2_results/charts/` (8 PNG: metrik internal, FPR E2, metrik eksternal, per-subtipe, confusion matrix, kurva ROC/PR, eksperimen hyperparameter, importance).

## 9. Keterbatasan

1. **Generalisasi lintas dataset buruk untuk KEDUA model** (recall ~0,5% di CIC-DDoS2019) — hasil jujur; tidak disembunyikan, tidak di-tune pada data eksternal.
2. **WebDDoS tidak terdeteksi** (0/362; 0/439 baris berlabel) — kelas di luar distribusi latih.
3. Kelas biner BENIGN/DDoS saja; PortScan/DoS/Bot dkk. di luar cakupan (memprediksi BENIGN untuk mereka **bukan** true positive).
4. CIC-DDoS2019 di-sub-sample 200 baris/file/label (seed 42) demi RAM; ~850 ribu baris invalid (negatif/non-hingga) dikecualikan dan dicatat.
5. Capture WebDDoS tanpa label → hanya distribusi skor.
6. Skor = vote RF, bukan probabilitas terkalibrasi; alert ≠ bukti serangan.
7. Metrik makro-F1 di E2 tidak berarti (satu kelas saja).
8. Tidak ada uji live/serangan nyata — hanya rekaman yang sah.

## 10. File dibuat & dimodifikasi

**Baru (dibuat):**
```
scripts/v2/flow_extractor_v2.py      scripts/v2/train_rf_v2.py
scripts/v2/test_flow_extractor_v2.py scripts/v2/evaluate_v2_external.py
scripts/v2/make_charts_v2.py         scripts/v2/predict_rf_v2.py
scripts/v2/dashboard_v2.py           scripts/v2/rf_v2_common.py
scripts/v1/diagnose_v1.py
models/random_forest_v2.joblib    models/rf_v2_metadata.json
rf_v2_results/ (summary_v2.txt, summary_external_v2.txt, diagnosis.txt,
  experiment_results.csv, v1_vs_v2_internal.csv, external_v1_vs_v2.csv,
  external_per_subtype.csv, external_scores.csv.gz, confusion_matrix_v2.csv,
  feature_importance_v2.csv, predictions_e1_v2.csv,
  webddos_pcap_predictions.csv, train_log.txt, train_err.txt)
rf_v2_results/charts/ (8 PNG)
rf_external_results_v2/ (predictions.csv, summary.txt)
outputs/ (captured_flows.csv, webddos_v2_flows.csv)   captures/ (WebDDoS.pcap)
README.md  requirements-rf.txt  FINAL_REPORT.md
datasets/ (8 parquet CICIDS2017 + 6 CSV CIC-DDoS2019, 4,9 GB)
```

**Dimodifikasi (tanpa menghapus artefak V1):**
```
scripts/v1/{train_rf,predict_rf,dashboard,flow_extractor}.py,
scripts/mistral/{evaluate,run_nids}.py
    → hanya lokasi dipindah ke scripts/v1, scripts/v2, scripts/mistral
      (ROOT disesuaikan ke parents[2]); perilaku & output tidak berubah
scripts/v1/diagnose_v1.py, scripts/v2/evaluate_v2_external.py → path data disesuaikan
```
**Tidak disentuh:** `models/random_forest.joblib`, `models/rf_metadata.json`, `rf_results/`, `rf_external_results/`, `evaluation_results/`, `run_nids.py` logika (Mistral), `requirements.txt`.

## 11. Cara menjalankan

```powershell
cd "C:\Ai Oi"

# Latih ulang V2 (±70 menit) — log: rf_v2_results\train_log.txt
python scripts\train_rf_v2.py

# Evaluasi eksternal + chart
python scripts\evaluate_v2_external.py
python scripts\make_charts_v2.py

# Prediksi dari data sendiri
python scripts\predict_rf_v2.py --csv  "path\capture.csv"
python scripts\predict_rf_v2.py --pcap "captures\traffic.pcapng"

# Dashboard (V2 + perbandingan V1)
python -m streamlit run scripts\dashboard_v2.py

# Ekstraksi fitur & unit test
python scripts\flow_extractor_v2.py "captures\x.pcapng" -o outputs\flows.csv
python scripts\test_flow_extractor_v2.py        # 53 assertion

# Mistral (opsional, Python 3.13 — tidak berubah)
C:\Users\Pongo\AppData\Local\Programs\Python\Python313\python.exe scripts\run_nids.py --file flows.jsonl
```

Dependensi: `python -m pip install -r requirements-rf.txt` (Python 3.14, sudah terpasang).

## 12. Langkah berikutnya

1. **Perluas korpus latih lintas-dataset** — mis. latih pada bagian tertentu CIC-DDoS2019 *dengan* dataset ketiga (CIC-IDS 2018 / MAWI / SU) tetap menjadi test eksternal, agar recall serangan 1-packet-0-payload terukur dan tidak lagi ~0%.
2. **Deteksi di luar distribusi (OOD)** — nilai `Flow Packets/s` ekstrem + payload nol + durasi µs adalah sinyal kuat serangan; bisa ditambahkan lapisan skor OOD yang divalidasi dengan benar (bukan aturan hardcoded untuk mem-bombastis metrik).
3. **Kalibrasi probabilitas** (isotonic/Platt) pada validasi agar ambang alert berarti.
4. **Tambah capture berlabel** (normal Wireshark PCAPNG, SYN flood) begitu tersedia untuk pengujian tingkat capture.
5. **Eksperimen class_weight & ambang** untuk menurunkan FNR E1 (25 FN) bila prioritas berubah ke recall.
6. Pertahankan protokol: test eksternal tidak pernah masuk latih/tuning; semua eksperimen tetap dicatat.
