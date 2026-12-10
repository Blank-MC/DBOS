"""NetraFlow: predict with Random Forest V2 on a CSV or a PCAP/PCAPNG capture.

Usage:
  python predict_rf_v2.py --csv "some_cicflowmeter_capture.csv"
  python predict_rf_v2.py --pcap "capture.pcapng"
  python predict_rf_v2.py --pcap "capture.pcap" --out my_predictions.csv

The feature transform (inf -> NaN -> training median, negatives clipped to 0)
is identical to the one used during training (rf_v2_common.transform).
Only load joblib files you created and trust.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2, extract_flows_df, report
from rf_v2_common import LABELS, clean_labels, transform

ROOT = Path(__file__).resolve().parents[2]


def load_model():
    metadata = json.loads(
        (ROOT / 'models' / 'rf_v2_metadata.json').read_text(encoding='utf-8'))
    model = joblib.load(ROOT / 'models' / 'random_forest_v2.joblib')
    # The final fit used numpy arrays, so feature_names_in_ may be absent;
    # the metadata is the source of truth and must match our feature list.
    if metadata.get('features') != FEATURES_V2:
        raise SystemExit('rf_v2_metadata.json does not match the V2 feature list.')
    names = list(getattr(model, 'feature_names_in_', metadata['features']))
    if names != FEATURES_V2:
        raise SystemExit('Model and metadata do not match expected features.')
    if set(model.classes_) != set(LABELS):
        raise SystemExit(f'Unexpected model classes: {list(model.classes_)}')
    return model, metadata


def load_csv(path: Path, metadata) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    data = pd.read_csv(path, encoding='utf-8-sig',
                       usecols=lambda c: c.strip() in FEATURES_V2 + ['Label'])
    data.columns = data.columns.str.strip()
    missing = set(FEATURES_V2) - set(data.columns)
    if missing:
        raise SystemExit(f'Missing features: {sorted(missing)}. Use original '
                         'CICFlowMeter feature definitions.')
    X = data[FEATURES_V2].apply(pd.to_numeric, errors='coerce')
    raw_labels = data['Label'] if 'Label' in data else None
    stats = {'rows_read': len(data), 'imputed': 0, 'clipped': 0}
    return X, raw_labels, stats


def load_pcap(path: Path) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    flows, stats = extract_flows_df(path, features=FEATURES_V2)
    info = {'rows_read': len(flows), 'imputed': 0, 'clipped': 0,
            'extraction': stats}
    return flows[FEATURES_V2], None, info


def grade(y_raw: pd.Series, pred: np.ndarray, model) -> list[str]:
    lines = []
    y = clean_labels(y_raw)
    known = y.notna().to_numpy()
    lines.append(f'Rows with unsupported or missing labels (not graded): '
                 f'{int((~known).sum()):,}')
    if not known.any():
        lines.append('No supported labels: accuracy and false positive rate '
                     'cannot be measured.')
        return lines
    actual = y[known].astype(str).to_numpy()
    graded = pred[known]
    lines.append(f'Accuracy on supported labels: '
                 f'{accuracy_score(actual, graded):.2%}')
    mat = confusion_matrix(actual, graded, labels=LABELS)
    lines.append('Confusion matrix (actual rows / predicted columns):\n'
                 + pd.DataFrame(mat, index=LABELS, columns=LABELS).to_string())
    if mat[0].sum():
        lines.append(f'False positive rate on BENIGN: {mat[0,1]}/{mat[0].sum()} '
                     f'= {mat[0,1]/mat[0].sum():.4%}')
    if mat[1].sum():
        lines.append(f'DDoS recall: {mat[1,1]}/{mat[1].sum()} '
                     f'= {mat[1,1]/mat[1].sum():.4%}')
    else:
        lines.append('No DDoS labels: DDoS recall cannot be measured.')
    if len(set(actual)) == 2:
        lines.append(classification_report(actual, graded, labels=LABELS,
                                           digits=4, zero_division=0))
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--csv', type=Path, help='CICFlowMeter CSV')
    src.add_argument('--pcap', type=Path, help='PCAP/PCAPNG capture')
    p.add_argument('--out', type=Path, default=None,
                   help='Output predictions CSV (default: rf_external_results_v2/)')
    p.add_argument('--report-extraction', action='store_true',
                   help='Print the flow-extraction statistics (PCAP input)')
    args = p.parse_args()

    model, metadata = load_model()
    medians = metadata['feature_medians']

    if args.csv:
        if args.csv.name == metadata.get('dataset'):
            raise SystemExit('Use a different capture CSV, not the original '
                             'training file.')
        X, raw_labels, info = load_csv(args.csv, metadata)
        source_name = args.csv.name
    else:
        if not args.pcap.is_file():
            raise SystemExit(f'Capture not found: {args.pcap}')
        X, raw_labels, info = load_pcap(args.pcap)
        source_name = args.pcap.name
        if args.report_extraction and info.get('extraction') is not None:
            print(report(info['extraction'], args.pcap))

    if X.empty:
        raise SystemExit('No rows to score.')

    # Non-finite values are imputed with the stored training medians;
    # negative values (impossible from the extractor) are clipped to 0.
    nonfinite = ~np.isfinite(X.to_numpy(dtype=np.float64))
    info['imputed'] = int(nonfinite.any(axis=1).sum())
    arr = X.to_numpy(dtype=np.float64)
    info['clipped'] = int((np.nan_to_num(arr, nan=0.0) < 0).any(axis=1).sum())

    t = perf_counter()
    features = transform(X, FEATURES_V2, medians)
    pred = model.predict(features)
    probs = model.predict_proba(features)[:, list(model.classes_).index('DDoS')]
    elapsed = perf_counter() - t

    result = pd.DataFrame({
        'source_row': np.arange(1, len(X) + 1),
        'predicted': pred,
        'ddos_score': probs,
    })
    if raw_labels is not None:
        result['actual'] = raw_labels.astype(str).str.strip().to_numpy()

    lines = [
        f'NetraFlow Random Forest V2 test: {source_name}',
        f'Features: {len(FEATURES_V2)} (V2) | model: random_forest_v2.joblib',
        f'Rows read: {info["rows_read"]:,}',
        f'Rows with imputed (non-finite) features: {info["imputed"]:,}',
        f'Rows with clipped (negative) features: {info["clipped"]:,}',
        f'Predictions: {len(X):,}',
        f'Predicted BENIGN: {int((pred == "BENIGN").sum()):,}',
        f'Predicted DDoS: {int((pred == "DDoS").sum()):,}',
        f'Batch predict + predict_proba time: {elapsed:.3f} s '
        f'({len(X)/max(elapsed, 1e-9):,.0f} flows/s)',
    ]
    if raw_labels is not None:
        lines += grade(raw_labels, pred, model)
    else:
        lines.append('No labels provided (PCAP input): accuracy and false '
                     'positive rate cannot be measured. Distribution above.')
    lines.append('Scores are Random Forest vote probabilities, not calibrated '
                 'confidence. Other attacks are outside model scope.')

    out_dir = ROOT / 'rf_external_results_v2'
    out_dir.mkdir(exist_ok=True)
    out_path = args.out or (out_dir / 'predictions.csv')
    result.to_csv(out_path, index=False)
    summary = '\n'.join(lines) + '\n'
    (out_dir / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary)
    print('Saved:', out_path)


if __name__ == '__main__':
    main()
