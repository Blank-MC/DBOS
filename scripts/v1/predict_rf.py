"""NetraFlow: predict on a separate CICFlowMeter CSV without retraining.
Usage: python predict_rf.py --csv "Monday-WorkingHours.pcap_ISCX.csv"
Only load joblib files you created and trust.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
LABELS = ['BENIGN', 'DDoS']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', required=True, type=Path)
    args = p.parse_args()
    metadata = json.loads((ROOT / 'models' / 'rf_metadata.json').read_text(encoding='utf-8'))
    features = metadata['features']
    model = joblib.load(ROOT / 'models' / 'random_forest.joblib')
    if list(model.feature_names_in_) != features or set(model.classes_) != set(LABELS):
        raise SystemExit('Model and metadata do not match expected feature names or classes.')
    if args.csv.name == metadata.get('dataset'):
        raise SystemExit('Use a different capture CSV, not the original training file.')
    data = pd.read_csv(args.csv, encoding='utf-8-sig', usecols=lambda c: c.strip() in features + ['Label'])
    data.columns = data.columns.str.strip()
    missing = set(features) - set(data.columns)
    if missing:
        raise SystemExit(f'Missing features: {sorted(missing)}. Use original CICFlowMeter feature definitions.')
    X = data[features].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(X).all(axis=1) & (X >= 0).all(axis=1)
    X = X.loc[valid]
    if X.empty:
        raise SystemExit('No valid rows.')
    t = perf_counter()
    pred = model.predict(X)
    probs = model.predict_proba(X)
    elapsed = perf_counter() - t
    result = pd.DataFrame({'source_row': X.index + 2, 'predicted': pred,
                           'ddos_score': probs[:, list(model.classes_).index('DDoS')]})
    lines = [f'NetraFlow separate-capture test: {args.csv.name}',
             f'Rows read: {len(data):,}', f'Invalid rows excluded: {int((~valid).sum()):,}',
             f'Predictions: {len(X):,}', f'Predicted BENIGN: {sum(pred == "BENIGN"):,}',
             f'Predicted DDoS: {sum(pred == "DDoS"):,}',
             f'Batch predict + predict_proba time: {elapsed:.3f} s']
    if 'Label' in data:
        raw = data.loc[valid, 'Label'].astype('string').str.strip()
        y = raw.str.upper().map({'BENIGN': 'BENIGN', 'DDOS': 'DDoS'})
        known = y.notna().to_numpy()
        result['actual'] = raw.to_numpy()
        lines.append(f'Rows with unsupported or missing labels (not graded): {int((~known).sum()):,}')
        if known.any():
            actual = y[known].astype(str).to_numpy()
            graded = pred[known]
            lines.append(f'Accuracy on supported labels: {accuracy_score(actual, graded):.2%}')
            mat = confusion_matrix(actual, graded, labels=LABELS)
            lines.append('Confusion matrix (actual rows / predicted columns):\n' + pd.DataFrame(mat, index=LABELS, columns=LABELS).to_string())
            if mat[0].sum():
                lines.append(f'False positive rate on BENIGN: {mat[0,1]}/{mat[0].sum()} = {mat[0,1]/mat[0].sum():.4%}')
            if mat[1].sum():
                lines.append(f'DDoS recall: {mat[1,1]}/{mat[1].sum()} = {mat[1,1]/mat[1].sum():.4%}')
            else:
                lines.append('No DDoS labels: DDoS recall and full binary performance cannot be evaluated.')
            if len(set(actual)) == 2:
                lines.append(classification_report(actual, graded, labels=LABELS, digits=4, zero_division=0))
    else:
        lines.append('No labels provided; accuracy and false positive rate cannot be measured.')
    lines.append('Scores are Random Forest vote probabilities, not calibrated confidence. Other attacks are outside model scope. A different capture from the same dataset is not independent network validation.')
    out = ROOT / 'rf_external_results'
    out.mkdir(exist_ok=True)
    result.to_csv(out / 'predictions.csv', index=False)
    summary = '\n'.join(lines) + '\n'
    (out / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary)
    print('Saved:', out)


if __name__ == '__main__':
    main()
