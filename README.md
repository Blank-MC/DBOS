# NetraFlow / BDOS - Deteksi DDoS (Random Forest)

Project ini adalah prototipe **NIDS sederhana** untuk mendeteksi trafik jaringan:
- **BENIGN** (normal)
- **DDoS** (serangan DDoS) sebagai *alert/peringatan* (bukan bukti 100%)

Model utama: **Random Forest V2** (21 fitur, kompatibel format fitur CICFlowMeter).
Dashboard dibuat dengan **Streamlit** dan bisa analisis file **CSV** atau **PCAP/PCAPNG** secara offline.

> Catatan penting: project ini **tidak butuh API key** dan **tidak butuh `.env` rahasia**. File `.env` hanya untuk konfigurasi lokal (mis. port dashboard).

---

## Isi Repo

- `Scripts/v2/dashboard_v2.py` = dashboard utama (V2)
- `Scripts/v2/train_rf_v2.py` = training model V2
- `Scripts/v2/predict_rf_v2.py` = prediksi dari CSV/PCAP
- `Scripts/v1/` = versi baseline (V1)
- `models/` = model yang sudah dilatih (`.joblib` + metadata)
- `run_dashboard_v2.bat` = **klik 2x untuk jalankan dashboard**
- `.env.example` = contoh konfigurasi environment

Folder data besar (`datasets/`, `captures/`, `outputs/`, hasil evaluasi) **tidak ikut ke GitHub** (lihat `.gitignore`).

---

## Kebutuhan Sistem

- Windows 10/11 (panduan ini pakai PowerShell)
- Python **3.11+** (disarankan 3.14)
- Internet (hanya saat install dependency pertama kali)

Cek Python:

```powershell
python --version
```

Jika `python` tidak dikenali, coba:

```powershell
py --version
```

---

## Cara Menjalankan (Dari Awal Sampai Jalan)

### 1. Ambil project

#### Opsi A - Clone dari GitHub
```powershell
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO
```

#### Opsi B - Download ZIP
1. Download ZIP dari GitHub
2. Extract
3. Buka folder project di PowerShell

Contoh:
```powershell
cd "E:\rezya\ai"
```

### 2. Buat virtual environment (`.venv`)

```powershell
python -m venv .venv
```

Jika command `python` tidak ada, pakai:
```powershell
py -3.14 -m venv .venv
```

### 3. Aktifkan venv (opsional, tapi berguna)

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell memblokir script aktivasi, jalankan ini sekali lalu coba lagi:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

> Kamu juga bisa **tanpa aktivasi** dengan langsung memakai `.\.venv\Scripts\python.exe`.

### 4. Install dependency

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-rf.txt
```

### 5. Buat file `.env` (konfigurasi lokal)

Copy dari contoh:

```powershell
Copy-Item .env.example .env
```

Isi default `.env`:
```env
STREAMLIT_PORT=8501
STREAMLIT_HEADLESS=false
MODELS_DIR=models
DATASETS_DIR=datasets
OUTPUTS_DIR=outputs
```

Kamu boleh ubah port kalau `8501` sudah dipakai (contoh `8502`).

### 6. Jalankan dashboard (cara paling gampang)

Double-click file:
- `run_dashboard_v2.bat`

Lalu buka browser ke:
- `http://localhost:8501` (atau port yang kamu set di `.env`)

Untuk stop dashboard: tutup jendela CMD yang terbuka.

---

## Cara Menjalankan Manual (PowerShell)

Dari folder project:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\Scripts\v2\dashboard_v2.py
```

Atau pakai port custom:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\Scripts\v2\dashboard_v2.py --server.port 8502
```

---

## Cara Pakai Dashboard

1. Buka dashboard
2. Pilih sumber file:
   - **Upload file** (CSV / PCAP / PCAPNG / CAP), atau
   - **Pakai file contoh (lokal)** dari folder `outputs/` / `captures/`
3. Klik **Analisis Sekarang**
4. Lihat hasil:
   - jumlah BENIGN vs DDoS
   - skor DDoS (0-1)
   - tabel prioritas
   - download hasil CSV

### Format input yang didukung
- **CSV**: harus punya 21 kolom fitur model V2 (format CICFlowMeter). Kolom `Label` opsional.
- **PCAP/PCAPNG**: dashboard akan ekstrak flow otomatis (TCP/UDP IPv4).

---

## Cara Upload Project ke GitHub (Dari Awal)

> Lakukan ini di folder project (`E:\rezya\ai`).

### 1. Pastikan file sensitif/data besar tidak ikut
Cek `.gitignore` sudah ada (repo ini sudah punya). Pastikan:
- `.env` **tidak ikut** (aman, sudah di-ignore)
- `datasets/` tidak ikut (besar)
- `.venv/` tidak ikut

### 2. Inisialisasi Git (jika belum)

```powershell
git init
git branch -M main
```

### 3. Cek status file

```powershell
git status
```

### 4. Tambahkan file project

```powershell
git add .
git status
```

Pastikan yang masuk masuk akal (kode, README, model, bat, `.env.example`, dll).

### 5. Commit

```powershell
git commit -m "Initial commit: NetraFlow/BDOS dashboard v2"
```

### 6. Buat repo kosong di GitHub
- Buka GitHub
- Klik **New repository**
- Isi nama repo
- Jangan centang "Add README" kalau repo lokal sudah punya README (biar tidak konflik)

### 7. Hubungkan remote dan push

Ganti URL dengan repo kamu:

```powershell
git remote add origin https://github.com/USERNAME/NAMA-REPO.git
git push -u origin main
```

Kalau GitHub minta login:
- pakai Git Credential Manager (biasanya muncul otomatis), atau
- pakai Personal Access Token (PAT) sebagai password saat diminta

### 8. Update selanjutnya

```powershell
git add .
git commit -m "Update dashboard/readme"
git push
```

---

## Menjalankan Training / Evaluasi (Opsional)

Semua perintah dijalankan dari root project.

### Latih model V2
```powershell
.\.venv\Scripts\python.exe .\Scripts\v2\train_rf_v2.py
```

### Prediksi dari CSV
```powershell
.\.venv\Scripts\python.exe .\Scripts\v2\predict_rf_v2.py --csv "outputs\test_ddos_synthetic_v2.csv"
```

### Prediksi dari PCAP
```powershell
.\.venv\Scripts\python.exe .\Scripts\v2\predict_rf_v2.py --pcap "captures\nama_file.pcapng"
```

### Evaluasi eksternal (butuh dataset lokal)
```powershell
.\.venv\Scripts\python.exe .\Scripts\v2\evaluate_v2_external.py
.\.venv\Scripts\python.exe .\Scripts\v2\make_charts_v2.py
```

---

## Struktur Project (Ringkas)

```text
.
├── run_dashboard_v2.bat          # Klik 2x untuk jalankan dashboard
├── .env.example                  # Contoh konfigurasi lokal
├── .env                          # Konfigurasi lokal (jangan di-commit)
├── README.md
├── requirements-rf.txt
├── models/
│   ├── random_forest_v2.joblib
│   ├── rf_v2_metadata.json
│   ├── random_forest.joblib
│   └── rf_metadata.json
├── Scripts/
│   ├── v1/
│   │   ├── dashboard.py
│   │   ├── train_rf.py
│   │   ├── predict_rf.py
│   │   └── ...
│   └── v2/
│       ├── dashboard_v2.py       # Dashboard utama
│       ├── train_rf_v2.py
│       ├── predict_rf_v2.py
│       ├── flow_extractor_v2.py
│       └── ...
├── datasets/                     # Lokal saja (di-ignore)
├── captures/                     # Lokal saja (di-ignore)
└── outputs/                      # Lokal saja (di-ignore)
```

---

## Troubleshooting

### 1. `Model gagal dimuat` / error `unpickle` / versi scikit-learn
Penyebab umum: versi `scikit-learn` di environment tidak cocok dengan model.

Solusi (pakai venv project):
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rf.txt
.\.venv\Scripts\python.exe -m streamlit run .\Scripts\v2\dashboard_v2.py
```

Project ini memakai model yang disimpan dengan metadata scikit-learn **1.9.1** (lihat `models/rf_v2_metadata.json`).

### 2. `python` tidak dikenali
- Install Python dari python.org, atau
- pakai launcher `py`

### 3. `streamlit` tidak dikenali
Jangan jalankan `streamlit` langsung kalau venv belum aktif. Pakai:
```powershell
.\.venv\Scripts\python.exe -m streamlit run .\Scripts\v2\dashboard_v2.py
```

### 4. Port 8501 sudah dipakai
Ubah `STREAMLIT_PORT` di `.env` (mis. `8502`) lalu jalankan lagi `run_dashboard_v2.bat`.

### 5. Upload CSV gagal / file besar
- Coba pakai mode file lokal (taruh file di `outputs/`)
- Atau naikkan limit upload di `.streamlit/config.toml` (sudah diset besar di project ini)

### 6. Tombol `.bat` langsung menutup
Jalankan lewat PowerShell untuk lihat error:
```powershell
.\run_dashboard_v2.bat
```

---

## Catatan Model & Batasan

- Kelas yang didukung: **BENIGN vs DDoS** saja.
- Serangan lain (PortScan, Brute Force, dll) tidak dilatih sebagai kelas target.
- Skor model adalah probabilitas vote Random Forest (bukan confidence terkalibrasi).
- Prediksi DDoS = **alert untuk investigasi**, bukan bukti serangan pasti.
- Analisis bersifat **offline** (file CSV/PCAP), bukan monitoring live.

---

## Lisensi / Dataset

- Kode project ini milik pemilik repo.
- Dataset CICIDS2017 / CIC-DDoS2019 mengikuti lisensi/sumber aslinya masing-masing.
- Jangan commit dataset besar ke GitHub.
