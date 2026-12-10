"""NetraFlow: external validation of Random Forest V1 and V2.

Data used here is NEVER used for training or hyper-parameter tuning:

  1. CIC-DDoS2019 (6 CSVs, 10.3 M rows) - attack traffic from a different
     dataset generation, with per-attack-subtype detection rates.
  2. CIC-DDoS-2019-WebDDoS.pcap - unlabelled captured traffic; only the
     prediction distribution and score statistics are reported (no accuracy
     claims). The labelled WebDDoS rows inside 01-12_UDPLag.csv (439 rows)
     provide the measurable reference for that attack class.

Both models are scored on IDENTICAL rows. Attacks are sub-sampled
reproducibly (seed 42, max 200k rows per file/label) to keep RAM modest;
BENIGN rows are kept in full.

Run:  python evaluate_v2_external.py
Writes: rf_v2_results/{external_v1_vs_v2.csv, external_per_subtype.csv,
        webddos_pcap_predictions.csv, summary_external_v2.txt}
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2, extract_flows_df
from rf_v2_common import (
    LABELS, compute_metrics, transform, valid_rows, numeric_frame,
)

ROOT = Path(__file__).resolve().parents[2]
DATA19 = ROOT / 'datasets' / 'cic_ddos_2019'
RESULTS = ROOT / 'rf_v2_results'
MODELS = ROOT / 'models'
SEED = 42
MAX_PER_LABEL = 200_000


def log(msg: str = '') -> None:
    text = str(msg)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode('ascii', 'replace').decode('ascii'), flush=True)


def load_external_files():
    """Load CIC-DDoS2019 files with reproducible per-label sub-sampling."""
    files = sorted(DATA19.glob('*.csv'))
    if not files:
        raise SystemExit(f'No CIC-DDoS2019 CSVs found in {DATA19}')
    parts, load_info = [], []
    rng = np.random.RandomState(SEED)
    for path in files:
        df = pd.read_csv(
            path, usecols=lambda c: c.strip() in set(FEATURES_V2) | {'Label'})
        df.columns = [c.strip() for c in df.columns]
        raw = len(df)
        y = df['Label'].astype(str).str.strip()
        X = numeric_frame(df, FEATURES_V2)
        ok = valid_rows(X)
        X, y = X[ok], y[ok]
        invalid = int((~ok).sum())

        keep_idx = []
        for label in sorted(y.unique()):
            pos = np.flatnonzero((y == label).to_numpy())
            if len(pos) > MAX_PER_LABEL:
                pos = rng.choice(pos, size=MAX_PER_LABEL, replace=False)
            keep_idx.append(pos)
        keep_idx = np.sort(np.concatenate(keep_idx))
        X, y = X.iloc[keep_idx], y.iloc[keep_idx]

        parts.append(pd.concat([X, y.rename('subtype')], axis=1)
                     .assign(__file=path.name))
        load_info.append({'file': path.name, 'raw_rows': raw,
                          'invalid_rows': invalid,
                          'analysed_rows': len(keep_idx)})
        log(f'  {path.name}: {raw:,} rows -> {len(keep_idx):,} analysed '
            f'({invalid:,} invalid excluded)')
        del df
    ext = pd.concat(parts, ignore_index=True)
    return ext, pd.DataFrame(load_info)


def score_models(models, X: pd.DataFrame, medians: dict):
    """Return dict {model_name: (pred, score)} on identical rows."""
    out = {}
    v1, v2 = models['V1'], models['V2']
    arr7 = X[FEATURES_V1].to_numpy(dtype=np.float64)
    pred = v1.predict(arr7)
    score = v1.predict_proba(arr7)[:, list(v1.classes_).index('DDoS')]
    out['V1'] = (pred, score)

    arr21 = transform(X, FEATURES_V2, medians)
    pred2 = v2.predict(arr21)
    score2 = v2.predict_proba(arr21)[:, list(v2.classes_).index('DDoS')]
    out['V2'] = (pred2, score2)
    return out


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    RESULTS.mkdir(exist_ok=True)
    log('NetraFlow external validation (V1 vs V2)')
    log('=' * 78)

    v1 = joblib.load(MODELS / 'random_forest.joblib')
    v2 = joblib.load(MODELS / 'random_forest_v2.joblib')
    import json
    meta = json.loads((MODELS / 'rf_v2_metadata.json').read_text(encoding='utf-8'))
    medians = meta['feature_medians']
    models = {'V1': v1, 'V2': v2}

    # ------------------------------------------------------------------ #
    # 1. CIC-DDoS2019 - held-out dataset, per-subtype detection
    # ------------------------------------------------------------------ #
    log('\n=== 1. CIC-DDoS2019 (held-out, never seen in training/tuning) ===')
    ext, load_info = load_external_files()
    y_true = ext['subtype'].to_numpy()
    benign_mask = y_true == 'BENIGN'
    binary = np.where(benign_mask, 'BENIGN', 'DDoS')

    scores = score_models(models, ext, medians)

    # Keep raw scores so the chart script can draw ROC/PR curves without
    # reloading 10 M rows.
    score_df = pd.DataFrame({
        'actual': binary,
        'subtype': y_true,
        'score_v1': scores['V1'][1].astype(np.float32),
        'score_v2': scores['V2'][1].astype(np.float32),
        'pred_v1': scores['V1'][0],
        'pred_v2': scores['V2'][0],
    })
    score_df.to_csv(RESULTS / 'external_scores.csv.gz', index=False,
                    compression='gzip')

    overall_rows = []
    for name, (pred, score) in scores.items():
        m = compute_metrics(binary, pred, score)
        m['model'] = name
        overall_rows.append(m)
        log(f"  {name}: acc={m['accuracy']:.4%} macroF1={m['f1_macro']:.4f} "
            f"FPR={m['fpr']:.6f} attack-recall={m['recall_ddos']:.4f} "
            f"AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
            f"CM=[[{m['tn']},{m['fp']}],[{m['fn']},{m['tp']}]]")
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(RESULTS / 'external_v1_vs_v2.csv', index=False)

    subtype_rows = []
    for name, (pred, score) in scores.items():
        for sub in sorted(set(y_true) - {'BENIGN'}):
            mask = y_true == sub
            n = int(mask.sum())
            detected = float((pred[mask] == 'DDoS').mean())
            subtype_rows.append({
                'model': name, 'subtype': sub, 'rows': n,
                'detected_as_ddos': detected,
                'missed': n - int((pred[mask] == 'DDoS').sum()),
                'mean_score': float(score[mask].mean()),
                'median_score': float(np.median(score[mask])),
            })
    sub_df = pd.DataFrame(subtype_rows)
    sub_df.to_csv(RESULTS / 'external_per_subtype.csv', index=False)
    log('\n  Per-attack-subtype detection rate (fraction flagged DDoS):')
    pivot = sub_df.pivot(index='subtype', columns='model',
                         values='detected_as_ddos')
    counts = sub_df[sub_df['model'] == 'V2'].set_index('subtype')['rows']
    for sub, row in pivot.iterrows():
        log(f'    {sub:14s} n={counts[sub]:>8,}  V1={row["V1"]:.4f}  '
            f'V2={row["V2"]:.4f}')

    # ------------------------------------------------------------------ #
    # 2. Unlabelled Web DDoS capture - distribution only
    # ------------------------------------------------------------------ #
    log('\n=== 2. CIC-DDoS-2019-WebDDoS.pcap (unlabelled capture) ===')
    pcap = ROOT / 'captures' / 'CIC-DDoS-2019-WebDDoS.pcap'
    pcap_rows = None
    if pcap.exists():
        flows, stats = extract_flows_df(pcap, features=FEATURES_V2)
        log(f'  extracted {len(flows):,} flows from {stats.packets_read:,} packets '
            f'({stats.flows_dropped_single_packet} single-packet flows dropped)')
        pcap_scores = score_models(models, flows, medians)
        out = flows[['Flow Duration', 'Total Fwd Packets',
                     'Total Backward Packets']].copy()
        for name, (pred, score) in pcap_scores.items():
            out[f'pred_{name}'] = pred
            out[f'score_{name}'] = score
        out.to_csv(RESULTS / 'webddos_pcap_predictions.csv', index=False)
        for name, (pred, score) in pcap_scores.items():
            n_ddos = int((pred == 'DDoS').sum())
            log(f'  {name}: {n_ddos:,}/{len(pred):,} flows flagged DDoS '
                f'({n_ddos / len(pred):.2%}) | score mean={score.mean():.4f} '
                f'p50={np.median(score):.4f} p95={np.percentile(score, 95):.4f} '
                f'max={score.max():.4f}')
        log('  NOTE: this capture has no ground-truth labels; only the')
        log('  prediction distribution is reported (no TP/FP claims).')
        pcap_rows = out
    else:
        log(f'  not found: {pcap}')

    # ------------------------------------------------------------------ #
    # summary
    # ------------------------------------------------------------------ #
    lines = [
        'NetraFlow external validation: V1 vs V2',
        '=' * 78,
        'Neither model saw any of this data during training or tuning.',
        '',
        'A. CIC-DDoS2019 (6 files, sub-sampled at 200k rows/file/label, seed 42)',
    ]
    for _, r in load_info.iterrows():
        lines.append(f"   {r['file']:26s} raw={r['raw_rows']:>9,}  "
                     f"invalid={r['invalid_rows']:>7,}  analysed={r['analysed_rows']:>8,}")
    lines.append('')
    lines.append('   Pooled metrics (all attacks vs BENIGN, identical rows):')
    for _, r in overall.iterrows():
        lines.append(
            f"   {r['model']}: acc={r['accuracy']:.4%}  macroF1={r['f1_macro']:.4f}  "
            f"weightedF1={r['f1_weighted']:.4f}  FPR={r['fpr']:.6f}  "
            f"FNR={r['fnr']:.6f}  specificity={r['specificity']:.6f}  "
            f"precision_DDoS={r['precision_ddos']:.4f}  "
            f"recall_DDoS={r['recall_ddos']:.4f}  AUC={r['roc_auc']:.4f}  "
            f"PR-AUC={r['pr_auc']:.4f}")
        lines.append(f"      confusion [[TN={r['tn']}, FP={r['fp']}], "
                     f"[FN={r['fn']}, TP={r['tp']}]]")
    lines.append('')
    lines.append('   Per-attack-subtype detection rate:')
    for sub, row in pivot.iterrows():
        lines.append(f"     {sub:14s} n={counts[sub]:>8,}  "
                     f"V1={row['V1']:.4f}  V2={row['V2']:.4f}")
    if pcap_rows is not None:
        lines += ['', 'B. Unlabelled Web DDoS capture (distribution only):']
        for name in ('V1', 'V2'):
            pred = pcap_rows[f'pred_{name}']
            score = pcap_rows[f'score_{name}']
            lines.append(
                f"   {name}: {int((pred == 'DDoS').sum()):,}/{len(pred):,} flows "
                f"flagged DDoS | score mean={score.mean():.4f} "
                f"p50={np.median(score):.4f} p95={np.percentile(score, 95):.4f}")
    lines += [
        '',
        'LIMITATIONS:',
        '  * CIC-DDoS2019 labels are preserved exactly as published; no relabelling.',
        '  * Attack rows are sub-sampled reproducibly (seed 42) for memory limits.',
        '  * The Web DDoS pcap carries no labels: distribution only.',
        '  * No other captures (normal Wireshark PCAPNG, SYN flood PCAP) were',
        '    found on this machine, so they could not be evaluated.',
    ]
    text = '\n'.join(lines) + '\n'
    (RESULTS / 'summary_external_v2.txt').write_text(text, encoding='utf-8')
    log('\n' + text)
    log(f'Wrote: {RESULTS / "summary_external_v2.txt"}')


if __name__ == '__main__':
    main()
