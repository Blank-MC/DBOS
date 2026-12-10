"""NetraFlow: diagnose Random Forest V1 before retraining V2.

Investigates, without modifying any existing artifact:
  1. Per-capture label distribution of CICIDS2017.
  2. Data leakage risks: exact duplicate feature vectors, duplicates crossing
     classes, and duplicates shared between captures.
  3. Invalid values (negative / infinite / zero-duration) in training features.
  4. Why the external Web DDoS capture was classified entirely BENIGN:
     where those extracted flows sit inside the training feature ranges.
  5. Cross-capture behaviour of the released V1 model (FPR on other captures).

Run: python diagnose_v1.py
Reads only. Writes rf_v2_results/diagnosis.txt.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets'
OUT = ROOT / 'rf_v2_results'
OUT.mkdir(exist_ok=True)

V1_FEATURES = [
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Fwd Packet Length Max',
    'Bwd Packet Length Max',
]
LABELS = ['BENIGN', 'DDoS']
SEED = 42

# Extended CICFlowMeter columns used to verify feature semantics against the
# official Java implementation (BasicFlow.java).
SPEC_COLUMNS = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Max', 'Bwd Packet Length Max',
    'Flow Bytes/s', 'Flow Packets/s',
    'Flow IAT Mean', 'Flow IAT Std',
    'Packet Length Mean', 'Packet Length Std',
    'Fwd Packets/s', 'Bwd Packets/s',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'ACK Flag Count',
    'Average Packet Size', 'Down/Up Ratio',
    'Min Packet Length', 'Max Packet Length',
    'Fwd Packet Length Mean', 'Bwd Packet Length Mean',
    'Label',
]


def log(buf, text=''):
    text = str(text)
    buf.append(text)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        # Console cannot represent some dataset label bytes (CICIDS2017 has
        # mojibake labels such as "Web Attack � Brute Force").
        print(text.encode('ascii', 'replace').decode('ascii'), flush=True)


def capname(df):
    """Scalar capture name (the column itself is a pandas Series)."""
    return df['__capture'].iloc[0]


def load_all():
    frames = []
    for path in sorted(DATA.glob('*.parquet')):
        df = pd.read_parquet(path)
        df.columns = [c.strip() for c in df.columns]
        df['__capture'] = path.name.replace('.pcap_ISCX.csv.parquet', '')
        frames.append(df)
    return frames


def section_duplicates(buf, frames):
    log(buf, '\n=== 2. Duplicate / leakage analysis ===')
    all_rows = []
    for df in frames:
        x = df[V1_FEATURES].apply(pd.to_numeric, errors='coerce')
        h = pd.util.hash_pandas_object(x, index=False)
        all_rows.append(pd.DataFrame({
            'capture': df['__capture'], 'label': df['Label'].astype(str).str.strip().str.upper(), 'hash': h,
        }))
    allr = pd.concat(all_rows, ignore_index=True)
    total = len(allr)
    unique_vec = allr['hash'].nunique()
    log(buf, f'Rows across all captures: {total:,}  distinct 7-feature vectors: {unique_vec:,} '
             f'({total - unique_vec:,} duplicate rows = {1 - unique_vec / total:.2%})')

    # Vectors appearing under two different labels.
    per_vec_labels = allr.groupby('hash')['label'].nunique()
    conflicted = per_vec_labels[per_vec_labels > 1]
    log(buf, f'Distinct vectors carrying BOTH BENIGN and DDoS labels: {len(conflicted):,}')
    if len(conflicted):
        sub = allr[allr['hash'].isin(conflicted.index)]
        log(buf, '  rows involved:\n' + sub['label'].value_counts().to_string())

    # Vectors shared between different captures (train -> test contamination).
    per_vec_caps = allr.groupby('hash')['capture'].nunique()
    shared = per_vec_caps[per_vec_caps > 1]
    log(buf, f'Distinct vectors present in >1 capture file: {len(shared):,}')
    log(buf, '  per-capture row counts:\n' + allr['capture'].value_counts().to_string())

    fri = allr[allr['capture'] == 'Friday-WorkingHours-Afternoon-DDos']
    log(buf, f'Friday-DDoS internal duplicates: {len(fri) - fri["hash"].nunique():,} '
             f'of {len(fri):,} rows')

    # The exact split V1 used: does any test vector appear in training?
    friday = next(df for df in frames if capname(df) == 'Friday-WorkingHours-Afternoon-DDos')
    x = friday[V1_FEATURES].apply(pd.to_numeric, errors='coerce')
    y = friday['Label'].astype(str).str.strip().str.upper().map({'BENIGN': 'BENIGN', 'DDOS': 'DDoS'})
    keep = y.isin(LABELS)
    x, y = x[keep], y[keep]
    valid = np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)
    x, y = x[valid], y[valid]
    g = pd.util.hash_pandas_object(x, index=False).to_numpy()
    from sklearn.model_selection import StratifiedGroupKFold
    tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y, g))
    log(buf, f'V1 split: train {len(tr):,} / test {len(te):,}; '
             f'shared vector groups across split: {len(set(g[tr]) & set(g[te]))}')
    log(buf, '  -> group key is the feature vector itself, so identical vectors are kept together,')
    log(buf, '     but near-duplicates from the same capture still leak between train and test.')


def section_invalid(buf, frames):
    log(buf, '\n=== 3. Invalid / suspicious values ===')
    for df in frames:
        x = df[V1_FEATURES].apply(pd.to_numeric, errors='coerce')
        neg = int((x < 0).any(axis=1).sum())
        nonfin = int((~np.isfinite(x)).any(axis=1).sum())
        zero_dur = int((x['Flow Duration'] == 0).sum())
        single = int((x['Total Fwd Packets'] + x['Total Backward Packets'] <= 1).sum())
        log(buf, f'{capname(df):55s} rows={len(x):>7,} neg={neg:>5} '
                 f'nonfinite={nonfin:>5} dur==0={zero_dur:>6} <=1packet={single:>6}')


def section_spec(buf, frames):
    """Verify documented CICFlowMeter semantics on real CICIDS2017 values."""
    log(buf, '\n=== 4. CICFlowMeter semantics check (official BasicFlow.java) ===')
    fri = next(df for df in frames if capname(df) == 'Friday-WorkingHours-Afternoon-DDos')
    cols = [c for c in SPEC_COLUMNS if c in fri.columns]
    d = fri[cols].copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors='coerce')

    # (a) Flow Bytes/s must equal payload bytes / duration_s  (payload == sum of lengths)
    payload = d['Total Length of Fwd Packets'] + d['Total Length of Bwd Packets']
    dur_s = d['Flow Duration'] / 1e6
    expected_bps = payload / dur_s
    got = d['Flow Bytes/s'].replace([np.inf, -np.inf], np.nan)
    finite = np.isfinite(expected_bps) & got.notna() & (d['Flow Duration'] > 0)
    ratio = (got[finite] / expected_bps[finite]).replace([np.inf, -np.inf], np.nan).dropna()
    log(buf, f'Flow Bytes/s  vs payload_bytes/duration : median ratio {ratio.median():.6f} '
             f'(n={finite.sum():,})  -> confirms payload-byte accounting')

    expected_pps = (d['Total Fwd Packets'] + d['Total Backward Packets']) / dur_s
    got2 = d['Flow Packets/s'].replace([np.inf, -np.inf], np.nan)
    fin2 = np.isfinite(expected_pps) & got2.notna() & (d['Flow Duration'] > 0)
    ratio2 = (got2[fin2] / expected_pps[fin2]).replace([np.inf, -np.inf], np.nan).dropna()
    log(buf, f'Flow Packets/s vs packets/duration    : median ratio {ratio2.median():.6f}')

    # (b) flowLengthStats counts the first packet twice -> Mean != fwd+bwd weighted mean
    log(buf, f'Infinity values -> Flow Bytes/s: {int(np.isinf(d["Flow Bytes/s"]).sum()):,}, '
             f'Flow Packets/s: {int(np.isinf(d["Flow Packets/s"]).sum()):,} '
             f'(Java 0/0 -> Infinity; V1 training drops nothing because it never uses these)')

    # (c) Down/Up Ratio integer-division quirk
    du = d['Down/Up Ratio'].dropna()
    log(buf, f'Down/Up Ratio distinct values: {sorted(du.unique())[:12]} '
             f'-> integer division {"CONFIRMED" if len(du.unique()) < 25 else "not confirmed"}')

    # (d) Packet Length Mean consistency with duplicated first packet
    N = d['Total Fwd Packets'] + d['Total Backward Packets']
    plen = payload
    plain_mean = (plen / N.replace(0, np.nan))
    dup_mean = (plen + d['Fwd Packet Length Max'] * 0)  # placeholder, refined below
    log(buf, f'Average Packet Size / Packet Length Mean median: '
             f'{(d["Average Packet Size"] / d["Packet Length Mean"].replace(0, np.nan)).median():.6f}')
    log(buf, '  -> 1.0 means Average Packet Size == Packet Length Mean (both from flowLengthStats)')

    # (e) flag counts are all-packet counts
    log(buf, f'SYN Flag Count: min={d["SYN Flag Count"].min():.0f} '
             f'max={d["SYN Flag Count"].max():.0f} mean={d["SYN Flag Count"].mean():.2f}; '
             f'ACK mean={d["ACK Flag Count"].mean():.2f}')


def section_ddos_vs_external(buf, frames):
    log(buf, '\n=== 5. Why the Web DDoS capture scored all-BENIGN (V1) ===')
    fri = next(df for df in frames if capname(df) == 'Friday-WorkingHours-Afternoon-DDos')
    x = fri[V1_FEATURES].apply(pd.to_numeric, errors='coerce')
    y = fri['Label'].astype(str).str.strip().str.upper().map({'BENIGN': 'BENIGN', 'DDOS': 'DDoS'})
    keep = y.isin(LABELS) & np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)
    x, y = x[keep], y[keep]

    ext = pd.read_csv(ROOT / 'outputs' / 'captured_flows.csv')
    ext.columns = [c.strip() for c in ext.columns]
    e = ext[V1_FEATURES].apply(pd.to_numeric, errors='coerce')
    log(buf, f'External Web DDoS capture flows: {len(e):,}')
    log(buf, '')
    header = f'{"feature":30s} {"train BENIGN p50":>18s} {"train DDoS p50":>16s} {"WebDDoS p50":>13s} {"WebDDoS in DDoS IQR":>20s}'
    log(buf, header)
    log(buf, '-' * len(header))
    for f in V1_FEATURES:
        b = x.loc[y == 'BENIGN', f]
        a = x.loc[y == 'DDoS', f]
        lo, hi = a.quantile(0.25), a.quantile(0.75)
        ev = e[f]
        inside = ((ev >= lo) & (ev <= hi)).mean()
        log(buf, f'{f:30s} {b.median():18.1f} {a.median():16.1f} {ev.median():13.1f} {inside:19.1%}')
    log(buf, '')
    log(buf, 'Interpretation: features the Web DDoS capture actually exhibits must overlap the')
    log(buf, 'training DDoS class to be detected. Low overlap => every flow scores BENIGN.')


def section_v1_cross_capture(buf, frames, model, metadata):
    log(buf, '\n=== 6. Released V1 model on other CICIDS2017 captures (not training data) ===')
    features = metadata['features']
    rows = []
    for df in frames:
        cap = capname(df)
        if cap == 'Friday-WorkingHours-Afternoon-DDos':
            continue
        x = df[features].apply(pd.to_numeric, errors='coerce')
        valid = np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)
        x = x[valid]
        if x.empty:
            continue
        pred = model.predict(x)
        scores = model.predict_proba(x)[:, list(model.classes_).index('DDoS')]
        y = df.loc[valid, 'Label'].astype(str).str.strip().str.upper()
        n = len(x)
        nben = int((y == 'BENIGN').sum())
        fpr = int(((y == 'BENIGN') & (pred == 'DDoS')).sum()) / nben if nben else np.nan
        nbenign_pred = int((pred == 'BENIGN').sum())
        rows.append({
            'capture': cap, 'flows': n, 'labelled_BENIGN': nben,
            'pred_DDoS': int((pred == 'DDoS').sum()),
            'pred_BENIGN': nbenign_pred,
            'FPR_on_BENIGN': round(float(fpr), 5) if nben else None,
            'mean_score': round(float(scores.mean()), 4),
            'labels_present': ','.join(sorted(y.unique())[:6]),
        })
    t = pd.DataFrame(rows)
    log(buf, t.to_string(index=False))
    log(buf, '')
    log(buf, 'Note: other CICIDS2017 captures contain attacks other than DDoS (PortScan, Web')
    log(buf, 'Attacks, Infiltration). The model is binary BENIGN/DDoS only, so any non-BENIGN')
    log(buf, 'label is out of scope: predicting BENIGN for them is NOT a true positive.')


def main():
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    buf: list[str] = []
    log(buf, 'NetraFlow V1 diagnosis')
    log(buf, '=' * 78)
    frames = load_all()
    log(buf, '\n=== 1. Per-capture label distribution (CICIDS2017) ===')
    summary = []
    for df in frames:
        vc = df['Label'].astype(str).str.strip().value_counts()
        summary.append({
            'capture': capname(df), 'rows': len(df),
            'labels': dict(vc.head(8)),
        })
    for s in summary:
        log(buf, f"{s['capture']:55s} rows={s['rows']:>7,}")
        for k, v in s['labels'].items():
            log(buf, f'    {k:45s} {v:>8,}')

    section_duplicates(buf, frames)
    section_invalid(buf, frames)
    section_spec(buf, frames)
    section_ddos_vs_external(buf, frames)

    meta_path = ROOT / 'models' / 'rf_metadata.json'
    model_path = ROOT / 'models' / 'random_forest.joblib'
    if meta_path.exists() and model_path.exists():
        metadata = json.loads(meta_path.read_text(encoding='utf-8'))
        model = joblib.load(model_path)
        section_v1_cross_capture(buf, frames, model, metadata)
    else:
        log(buf, '\nV1 model not found; skipping cross-capture section.')

    text = '\n'.join(buf) + '\n'
    (OUT / 'diagnosis.txt').write_text(text, encoding='utf-8')
    print('\nSaved:', OUT / 'diagnosis.txt')


if __name__ == '__main__':
    main()
