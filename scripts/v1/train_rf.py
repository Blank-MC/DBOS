"""NetraFlow: train a binary BENIGN / DDoS Random Forest baseline.
Run: python train_rf.py [--csv path/to/file.csv]
Only flow statistics are used; IPs, ports, timestamps and labels are not features.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

FEATURES = [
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
ROOT = Path(__file__).resolve().parents[2]


def locate_csv(path):
    if path:
        return Path(path)
    matches = sorted(set(ROOT.glob('*[Dd][Dd][Oo][Ss]*.csv')) |
                     set((ROOT / 'datasets').glob('*[Dd][Dd][Oo][Ss]*.csv')))
    if len(matches) != 1:
        raise SystemExit('Specify the dataset: python train_rf.py --csv "path_to_dataset.csv"')
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv')
    parser.add_argument('--trees', type=int, default=100)
    args = parser.parse_args()
    csv_path = locate_csv(args.csv)
    print('Dataset:', csv_path, flush=True)
    # Original CICIDS2017 CSV headings often contain leading spaces.
    required = set(FEATURES + ['Label'])
    data = pd.read_csv(csv_path, encoding='utf-8-sig',
                       usecols=lambda c: c.strip() in required)
    data.columns = data.columns.str.strip()
    missing = required.difference(data.columns)
    if missing:
        raise SystemExit(f'Missing CSV columns: {sorted(missing)}. Check the dataset format.')
    raw_count = len(data)
    data['Label'] = data['Label'].astype('string').str.strip().str.upper().map(
        {'BENIGN': 'BENIGN', 'DDOS': 'DDoS'})
    data = data.dropna(subset=['Label']).copy()
    filtered = raw_count - len(data)
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(data[FEATURES]).all(axis=1) & (data[FEATURES] >= 0).all(axis=1)
    invalid = int((~valid).sum())
    data = data.loc[valid].reset_index(drop=True)
    X = data[FEATURES]
    y = data['Label'].astype(str)
    print(f'Rows: {raw_count:,} | other/missing labels excluded: {filtered:,} | invalid features excluded: {invalid:,}')
    print('Clean label counts:\n' + y.value_counts().to_string(), flush=True)
    if set(y.unique()) != set(LABELS):
        raise SystemExit('Both BENIGN and DDoS classes must be present.')
    # Keep identical feature vectors on the same side of the split, even if labels differ.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    for label in LABELS:
        if len(np.unique(groups[y.to_numpy() == label])) < 5:
            raise SystemExit(f'Not enough distinct feature vectors for {label}.')
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    assert not set(groups[train_idx]).intersection(groups[test_idx])
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    if set(y_train.unique()) != set(LABELS) or set(y_test.unique()) != set(LABELS):
        raise SystemExit('A split lacks one class; inspect the dataset before training.')
    print(f'Train: {len(X_train):,} | Test: {len(X_test):,}', flush=True)
    print('Training Random Forest on CPU...', flush=True)
    model = RandomForestClassifier(n_estimators=args.trees, max_depth=20,
                                   class_weight='balanced', random_state=SEED, n_jobs=-1)
    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start
    start = perf_counter()
    pred = model.predict(X_test)
    batch_seconds = perf_counter() - start
    report = classification_report(y_test, pred, labels=LABELS, digits=4, zero_division=0)
    matrix = pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS), index=LABELS, columns=LABELS)
    accuracy = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, labels=LABELS, average='macro', zero_division=0)
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    summary = (
        'NetraFlow Random Forest baseline (BENIGN vs DDoS)\n'
        f'Dataset: {csv_path.name}\nscikit-learn: {sklearn.__version__}\n'
        f'Raw rows: {raw_count:,}\nOther/missing labels excluded: {filtered:,}\nInvalid features excluded: {invalid:,}\n'
        f'Train: {len(X_train):,}\n{y_train.value_counts().to_string()}\n'
        f'Test: {len(X_test):,}\n{y_test.value_counts().to_string()}\n'
        'Split: first fold of 5-fold stratified group split, grouped by identical feature vectors.\n'
        f'Accuracy: {accuracy:.2%}\nMacro F1: {f1:.4f}\n\n{report}\n'
        f'Confusion matrix (actual rows, predicted columns):\n{matrix.to_string()}\n\n'
        f'Training time: {train_seconds:.2f} s\nBatch prediction time: {batch_seconds:.3f} s\n'
        f'Batch mean per flow: {batch_seconds / len(X_test) * 1000:.4f} ms (not single-flow latency)\n'
        f'\nFeature importance:\n{importance.to_string()}\n\n'
        'LIMITATION: internal holdout from one capture file, not independent network validation.\n'
        'Exact feature duplicates cannot cross partitions, but correlated flows from the same capture can.\n'
        'Only BENIGN and DDoS are supported. Live input must match CICFlowMeter feature definitions.\n'
    )
    models = ROOT / 'models'
    results = ROOT / 'rf_results'
    models.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    joblib.dump(model, models / 'random_forest.joblib')
    (models / 'rf_metadata.json').write_text(json.dumps({
        'features': FEATURES, 'labels': LABELS, 'sklearn_version': sklearn.__version__,
        'dataset': csv_path.name, 'seed': SEED,
        'scope': 'BENIGN vs DDoS only; CICFlowMeter feature definitions'
    }, indent=2), encoding='utf-8')
    (results / 'summary.txt').write_text(summary, encoding='utf-8')
    matrix.to_csv(results / 'confusion_matrix.csv')
    pd.DataFrame({'actual': y_test.to_numpy(), 'predicted': pred}).to_csv(results / 'predictions.csv', index=False)
    importance.rename('importance').to_csv(results / 'feature_importance.csv')
    print('\n' + summary)
    print('Saved:', models / 'random_forest.joblib')
    print('Report:', results / 'summary.txt')


if __name__ == '__main__':
    main()
