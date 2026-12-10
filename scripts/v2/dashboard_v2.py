"""NetraFlow V2 - Dashboard deteksi DDoS sederhana (offline).

Jalankan dari folder project:
  .\\.venv\\Scripts\\python -m streamlit run scripts/v2/dashboard_v2.py
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2, extract_flows_df  # noqa: E402
from rf_v2_common import LABELS, clean_labels, compute_metrics, transform  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "rf_v2_results"
OUTPUTS_DIR = ROOT / "outputs"
CAPTURES_DIR = ROOT / "captures"
DATASETS_DIR = ROOT / "datasets"


def load_engines():
    v2_meta = json.loads((MODELS_DIR / "rf_v2_metadata.json").read_text(encoding="utf-8"))
    v2 = joblib.load(MODELS_DIR / "random_forest_v2.joblib")
    if v2_meta.get("features") != FEATURES_V2:
        raise ValueError("Fitur model V2 tidak cocok dengan metadata.")
    engines = {"V2": (v2, v2_meta)}
    v1_path = MODELS_DIR / "random_forest.joblib"
    if v1_path.exists():
        try:
            v1_meta = json.loads((MODELS_DIR / "rf_metadata.json").read_text(encoding="utf-8"))
            v1 = joblib.load(v1_path)
            if list(v1.feature_names_in_) == FEATURES_V1:
                engines["V1"] = (v1, v1_meta)
        except Exception:
            pass
    return engines


def maybe_read_csv(path: Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def analyze(frames: pd.DataFrame, engines, medians):
    X = frames[FEATURES_V2].apply(pd.to_numeric, errors="coerce")
    nonfinite = ~np.isfinite(X.to_numpy(dtype=np.float64))
    imputed = int(nonfinite.any(axis=1).sum())
    out = pd.DataFrame({"baris": np.arange(1, len(X) + 1)})

    v2, _ = engines["V2"]
    arr = transform(X, FEATURES_V2, medians)
    t0 = perf_counter()
    out["prediksi"] = v2.predict(arr)
    out["skor_ddos"] = v2.predict_proba(arr)[:, list(v2.classes_).index("DDoS")]
    waktu = perf_counter() - t0

    if "V1" in engines:
        v1, _ = engines["V1"]
        arr7 = X[FEATURES_V1].to_numpy(dtype=np.float64)
        out["prediksi_v1"] = v1.predict(arr7)
        out["skor_ddos_v1"] = v1.predict_proba(arr7)[:, list(v1.classes_).index("DDoS")]

    if "Label" in frames:
        out["label_asli"] = frames["Label"].astype(str).str.strip().to_numpy()

    # kolom ringkas untuk ditampilkan
    for col in ["Flow Packets/s", "Flow Bytes/s", "SYN Flag Count", "Flow Duration", "Total Fwd Packets"]:
        if col in X.columns:
            out[col] = X[col].to_numpy()

    stats = {"rows": len(X), "imputed": imputed, "seconds": waktu}
    return out, stats


def load_input_file(file_obj, name: str):
    suffix = Path(name).suffix.lower()
    if suffix in (".pcap", ".pcapng", ".cap"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_obj.getvalue())
            tmp_path = Path(tmp.name)
        try:
            flows, ext = extract_flows_df(tmp_path, features=FEATURES_V2)
        finally:
            tmp_path.unlink(missing_ok=True)
        if flows.empty:
            raise ValueError("Tidak ada flow TCP/UDP IPv4 yang bisa dibaca dari PCAP ini.")
        return flows, {"kind": "pcap", "extraction": ext.as_dict()}
    data = pd.read_csv(
        file_obj,
        encoding="utf-8-sig",
        usecols=lambda c: c.strip() in FEATURES_V2 + ["Label"],
    )
    data.columns = data.columns.str.strip()
    missing = set(FEATURES_V2) - set(data.columns)
    if missing:
        contoh = ", ".join(sorted(list(missing))[:5])
        raise ValueError(f"Kolom fitur kurang ({len(missing)} kolom). Contoh yang hilang: {contoh}")
    return data, {"kind": "csv", "extraction": None}


def load_local_file(path: Path):
    suffix = path.suffix.lower()
    if suffix in (".pcap", ".pcapng", ".cap"):
        flows, ext = extract_flows_df(path, features=FEATURES_V2)
        if flows.empty:
            raise ValueError("Tidak ada flow TCP/UDP IPv4 yang bisa dibaca dari PCAP ini.")
        return flows, {"kind": "pcap", "extraction": ext.as_dict()}
    data = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=lambda c: c.strip() in FEATURES_V2 + ["Label"],
    )
    data.columns = data.columns.str.strip()
    missing = set(FEATURES_V2) - set(data.columns)
    if missing:
        contoh = ", ".join(sorted(list(missing))[:5])
        raise ValueError(f"Kolom fitur kurang ({len(missing)} kolom). Contoh yang hilang: {contoh}")
    return data, {"kind": "csv", "extraction": None}


def list_local_examples():
    preferred = [
        OUTPUTS_DIR / "webddos_v2_flows.csv",
        OUTPUTS_DIR / "captured_flows.csv",
        OUTPUTS_DIR / "test_ddos_only.csv",
        OUTPUTS_DIR / "test_ddos_sample_balanced.csv",
        CAPTURES_DIR / "CIC-DDoS-2019-WebDDoS.pcap",
    ]
    found = [p for p in preferred if p.exists()]
    for folder in (OUTPUTS_DIR, CAPTURES_DIR, DATASETS_DIR):
        if folder.exists():
            for p in sorted(folder.glob("*")):
                if p.suffix.lower() in {".csv", ".pcap", ".pcapng", ".cap"} and p not in found:
                    found.append(p)
    return found


def fmt_pct(x):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "-"
    return f"{x * 100:.2f}%"


def eval_if_labeled(result: pd.DataFrame):
    if "label_asli" not in result.columns:
        return None
    y = clean_labels(result["label_asli"])
    known = y.notna()
    if not known.any():
        return {"excluded": len(result), "metrics": None, "matrix": None}
    yt = y[known].astype(str).to_numpy()
    yp = result.loc[known, "prediksi"].astype(str).to_numpy()
    ys = pd.to_numeric(result.loc[known, "skor_ddos"], errors="coerce").to_numpy(dtype=float)
    m = compute_metrics(yt, yp, ys)
    matrix = pd.crosstab(y[known], result.loc[known, "prediksi"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    return {"excluded": int((~known).sum()), "metrics": m, "matrix": matrix}
def main():
    import streamlit as st

    st.set_page_config(page_title="BDOS | DDoS Detector", page_icon="🛡️", layout="wide")
    st.title("🛡️ BDOS")
    st.caption("BDOS (Basic DDoS Detector) ? NIDS sederhana untuk mendeteksi traffic BENIGN vs DDoS dari file CSV/PCAP (offline).")
    st.warning("Catatan: ini prototipe. Hasil DDoS = *alert/peringatan*, bukan bukti 100% serangan.")

    try:
        engines = load_engines()
    except Exception as e:
        st.error(f"Model gagal dimuat: {e}")
        st.info("Pastikan file model ada di folder `models/` dan jalankan dengan Python .venv project.")
        st.code("cd /d E:\\rezya\\ai\n.\\.venv\\Scripts\\python -m streamlit run scripts/v2/dashboard_v2.py")
        return

    medians = engines["V2"][1]["feature_medians"]

    # ===== Sidebar sederhana =====
    with st.sidebar:
        st.header("1) Pilih file")
        mode = st.radio("Sumber file", ["Upload file", "Pakai file contoh (lokal)"], index=0)
        threshold = st.slider("Batas skor DDoS (untuk tabel prioritas)", 0.10, 0.95, 0.50, 0.05)
        st.caption("Skor makin besar = makin mirip pola DDoS menurut model.")

    selected_name = None
    file_bytes = None
    local_path = None

    if mode == "Upload file":
        up = st.file_uploader("Upload CSV / PCAP / PCAPNG", type=["csv", "pcap", "pcapng", "cap"])
        if up is not None:
            selected_name = up.name
            file_bytes = up.getvalue()
    else:
        examples = list_local_examples()
        if not examples:
            st.info("Belum ada file contoh di folder `outputs/` atau `captures/`.")
        else:
            labels = [str(p.relative_to(ROOT)) for p in examples]
            pick = st.selectbox("Pilih file contoh", labels)
            local_path = ROOT / pick
            selected_name = local_path.name

    st.markdown("### 2) Jalankan analisis")
    run = st.button("🔍 Analisis Sekarang", type="primary", use_container_width=False)
    input_key = (mode, selected_name, len(file_bytes) if file_bytes else (str(local_path) if local_path else ""))

    if selected_name is None:
        st.info("Pilih file dulu, lalu klik **Analisis Sekarang**.")
        _render_simple_help(st)
        return

    if run:
        try:
            with st.spinner("Sedang memproses file..."):
                if local_path is not None:
                    frames, meta = load_local_file(local_path)
                else:
                    bio = io.BytesIO(file_bytes)
                    bio.name = selected_name
                    frames, meta = load_input_file(bio, selected_name)
                result, stats = analyze(frames, engines, medians)
                stats["name"] = selected_name
                stats["kind"] = meta.get("kind")
                stats["extraction"] = meta.get("extraction")
            st.session_state["simple_result"] = (input_key, result, stats)
        except Exception as e:
            st.error(f"Gagal analisis: {e}")
            st.caption("Tips: kalau CSV, pastikan format fitur CICFlowMeter. Kalau PCAP, pastikan berisi traffic TCP/UDP IPv4.")
            return

    saved = st.session_state.get("simple_result")
    if not saved or saved[0] != input_key:
        st.info("Klik **Analisis Sekarang** untuk melihat hasil.")
        _render_simple_help(st)
        return

    _, result, stats = saved

    # ===== Hasil ringkas =====
    st.markdown("### 3) Hasil")
    total = len(result)
    ddos_n = int((result["prediksi"] == "DDoS").sum())
    benign_n = int((result["prediksi"] == "BENIGN").sum())
    rate = (ddos_n / total * 100) if total else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total flow dianalisis", f"{total:,}")
    c2.metric("Aman (BENIGN)", f"{benign_n:,}")
    c3.metric("Alert DDoS", f"{ddos_n:,}")
    c4.metric("Persentase alert", f"{rate:.2f}%")

    if ddos_n == 0:
        st.success("Tidak ada flow yang diprediksi DDoS oleh model V2.")
    elif rate < 5:
        st.warning(f"Ada {ddos_n:,} alert DDoS (jumlah kecil). Cek tabel prioritas di bawah.")
    else:
        st.error(f"Ada {ddos_n:,} alert DDoS. Perlu dicek lebih lanjut.")

    st.caption(f"File: **{stats.get('name','-')}** | Jenis: {stats.get('kind','-')} | Waktu analisis: {stats.get('seconds',0):.3f} detik")

    if stats.get("kind") == "pcap" and stats.get("extraction"):
        ex = stats["extraction"]
        with st.expander("Detail ekstraksi PCAP (opsional)"):
            st.write({
                "packet_terbaca": ex.get("packets_read", 0),
                "packet_dipakai": ex.get("packets_used", 0),
                "flow_terbentuk": ex.get("flows_emitted", 0),
            })

    tab1, tab2, tab3 = st.tabs(["Tabel Prioritas", "Semua Hasil", "Penjelasan / Evaluasi"])

    with tab1:
        st.subheader("Flow yang perlu dicek dulu")
        st.caption("Diurutkan dari skor DDoS tertinggi.")
        prio = result.copy()
        prio["skor_ddos"] = pd.to_numeric(prio["skor_ddos"], errors="coerce")
        prio = prio[prio["skor_ddos"] >= float(threshold)].sort_values("skor_ddos", ascending=False)
        if prio.empty:
            st.info(f"Tidak ada flow dengan skor DDoS >= {threshold:.2f}. Coba turunkan batas skor di sidebar.")
        else:
            st.dataframe(prio.head(200), use_container_width=True, hide_index=True)
            st.caption("Menampilkan maksimal 200 baris teratas.")

    with tab2:
        st.subheader("Semua hasil prediksi")
        only_ddos = st.checkbox("Tampilkan hanya DDoS", value=False)
        view = result[result["prediksi"] == "DDoS"] if only_ddos else result
        st.dataframe(view.head(1000), use_container_width=True, hide_index=True)
        st.caption("Menampilkan maksimal 1000 baris di layar. Download CSV untuk data lengkap.")

        csv_bytes = result.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download hasil lengkap (CSV)", csv_bytes, file_name="hasil_deteksi_v2.csv", mime="text/csv")

    with tab3:
        st.subheader("Cara baca hasil (sederhana)")
        st.markdown(
            """
- **BENIGN** = traffic terlihat normal menurut model.
- **DDoS** = traffic terlihat mirip pola serangan DDoS menurut model (ini *alert*, bukan bukti pasti).
- **skor_ddos** = angka 0 sampai 1. Makin dekat ke 1, makin mencurigakan.
- Dashboard ini **offline** (analisis file), bukan monitoring jaringan live.
            """
        )

        ev = eval_if_labeled(result)
        if ev is None:
            st.info("File ini tidak punya kolom `Label` (ground truth), jadi akurasi tidak bisa dihitung.")
        else:
            st.markdown("#### Evaluasi (karena file punya label)")
            st.caption(f"Baris label yang diabaikan (bukan BENIGN/DDoS): {ev['excluded']:,}")
            if ev["metrics"] is None:
                st.warning("Label tidak bisa dievaluasi.")
            else:
                m = ev["metrics"]
                a,b,c,d = st.columns(4)
                a.metric("Akurasi", fmt_pct(m.get("accuracy")))
                b.metric("Recall DDoS", fmt_pct(m.get("recall_ddos")))
                c.metric("FPR BENIGN", fmt_pct(m.get("fpr")))
                d.metric("Precision DDoS", fmt_pct(m.get("precision_ddos")))
                st.write("Confusion matrix (aktual vs prediksi):")
                st.dataframe(ev["matrix"], use_container_width=True)

        st.markdown("#### Perbandingan model (singkat)")
        internal = maybe_read_csv(RESULTS_DIR / "v1_vs_v2_internal.csv")
        if internal is not None and not internal.empty:
            cols = [c for c in ["set", "model", "accuracy", "fpr", "recall_ddos", "precision_ddos"] if c in internal.columns]
            st.dataframe(internal[cols], use_container_width=True, hide_index=True)
        else:
            st.caption("File hasil perbandingan internal tidak ditemukan.")

    _render_simple_help(st)


def _render_simple_help(st):
    with st.expander("Bantuan singkat"):
        st.markdown(
            """
**Format file yang bisa dipakai**
- **CSV**: hasil/format fitur CICFlowMeter (harus punya 21 kolom fitur yang dipakai model V2).
- **PCAP/PCAPNG**: file capture jaringan. Dashboard akan mengekstrak flow otomatis.

**Kalau bingung mulai dari mana**
- Pilih **Pakai file contoh (lokal)** lalu klik **Analisis Sekarang**.

**Kalau upload CSV gagal karena terlalu besar**
- Sudah dinaikkan limit upload di `.streamlit/config.toml` (1024 MB).
- Atau taruh file CSV ke folder `outputs/` lalu pakai mode file lokal.
            """
        )


if __name__ == "__main__":
    main()
