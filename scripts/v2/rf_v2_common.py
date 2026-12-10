"""NetraFlow V2 shared helpers: label cleaning, feature transform, metrics.

Used by train_rf_v2.py, evaluate_v2_external.py, predict_rf_v2.py and
dashboard_v2.py so that training and inference apply *identical* transforms.

Feature transform contract (training and inference):
  1. coerce to numeric
  2. +/- infinity  -> NaN
  3. NaN           -> training-median of that feature (medians stored in model
                      metadata; computed on the training pool only)
  4. negative values -> clipped to 0 (training data never contains negatives:
                      rows with negative features were excluded, matching V1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = ['BENIGN', 'DDoS']


# --- labels ---------------------------------------------------------------

def clean_labels(series: pd.Series) -> pd.Series:
    """Map raw dataset labels to BENIGN/DDoS; anything else -> NaN (excluded).

    Unknown attack types are never relabelled BENIGN, they are dropped.
    """
    return (series.astype('string').str.strip().str.upper()
            .map({'BENIGN': 'BENIGN', 'DDOS': 'DDoS'}))


# --- features -------------------------------------------------------------

def numeric_frame(df: pd.DataFrame, features) -> pd.DataFrame:
    out = df[list(features)].apply(pd.to_numeric, errors='coerce')
    return out


def valid_rows(X: pd.DataFrame) -> pd.Series:
    """Rows usable for training: finite and non-negative in every feature."""
    return np.isfinite(X).all(axis=1) & (X >= 0).all(axis=1)


def fit_medians(X: pd.DataFrame) -> dict:
    """Training-set medians, used to impute NaN at inference time."""
    arr = X.to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    medians = {}
    for i, name in enumerate(X.columns):
        col = arr[:, i]
        m = np.nanmedian(col) if np.isfinite(col).any() else 0.0
        medians[name] = float(m)
    return medians


def transform(X, features, medians: dict) -> np.ndarray:
    """Apply the stored transform. Identical at training and inference."""
    if isinstance(X, pd.DataFrame):
        arr = X[list(features)].to_numpy(dtype=np.float64, copy=True)
    else:
        arr = np.asarray(X, dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    for i, name in enumerate(features):
        col = arr[:, i]
        nan = np.isnan(col)
        if nan.any():
            col[nan] = medians.get(name, 0.0)
    np.clip(arr, 0.0, None, out=arr)
    return arr


# --- scorers (signature: estimator, X, y  -> float) ------------------------

def fpr_scorer(estimator, X, y) -> float:
    """False positive rate on BENIGN rows (lower is better)."""
    y = np.asarray(y)
    pred = estimator.predict(X)
    benign = y == 'BENIGN'
    n = int(benign.sum())
    if n == 0:
        return 0.0
    return float(((pred == 'DDoS') & benign).sum() / n)


def roc_auc_scorer(estimator, X, y) -> float:
    """ROC-AUC with DDoS as the positive class."""
    classes = list(estimator.classes_)
    idx = classes.index('DDoS') if 'DDoS' in classes else 1
    score = estimator.predict_proba(X)[:, idx]
    yb = (np.asarray(y) == 'DDoS').astype(int)
    if yb.min() == yb.max():
        return float('nan')
    return float(roc_auc_score(yb, score))


SCORING = {
    'f1_macro': 'f1_macro',
    'fpr': fpr_scorer,
    'roc_auc': roc_auc_scorer,
}


# --- metrics --------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Full metric set required by the evaluation protocol."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = precision_score(y_true, y_pred, labels=LABELS, average=None,
                                zero_division=0)
    recall = recall_score(y_true, y_pred, labels=LABELS, average=None,
                          zero_division=0)

    out = {
        'n': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_benign': float(precision[0]),
        'precision_ddos': float(precision[1]),
        'recall_benign': float(recall[0]),
        'recall_ddos': float(recall[1]),
        'precision_macro': float(precision_score(y_true, y_pred, labels=LABELS,
                                                 average='macro', zero_division=0)),
        'precision_weighted': float(precision_score(y_true, y_pred, labels=LABELS,
                                                    average='weighted', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, labels=LABELS,
                                           average='macro', zero_division=0)),
        'recall_weighted': float(recall_score(y_true, y_pred, labels=LABELS,
                                              average='weighted', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, labels=LABELS,
                                   average='macro', zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, labels=LABELS,
                                      average='weighted', zero_division=0)),
        'fpr': float(fp / (fp + tn)) if (fp + tn) else float('nan'),
        'fnr': float(fn / (fn + tp)) if (fn + tp) else float('nan'),
        'specificity': float(tn / (tn + fp)) if (tn + fp) else float('nan'),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'roc_auc': float('nan'),
        'pr_auc': float('nan'),
    }
    if y_score is not None:
        yb = (y_true == 'DDoS').astype(int)
        if yb.min() != yb.max():
            out['roc_auc'] = float(roc_auc_score(yb, y_score))
            out['pr_auc'] = float(average_precision_score(yb, y_score))
    return out


def single_flow_latency_ms(model, X, samples: int = 100, warmup: int = 10) -> dict:
    """Mean/median latency of predicting ONE flow at a time."""
    from time import perf_counter
    row = X[:1]
    for _ in range(warmup):
        model.predict(row)
    times = []
    for i in range(samples):
        t0 = perf_counter()
        model.predict(row)
        times.append((perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {'mean_ms': float(arr.mean()), 'median_ms': float(np.median(arr)),
            'p95_ms': float(np.percentile(arr, 95)), 'samples': samples}


def batch_throughput(model, X) -> dict:
    """Rows/second for a single batch predict call."""
    from time import perf_counter
    if len(X) == 0:
        return {'rows_per_s': float('nan'), 'seconds': 0.0, 'rows': 0}
    t0 = perf_counter()
    model.predict(X)
    dt = perf_counter() - t0
    return {'rows_per_s': len(X) / dt, 'seconds': dt, 'rows': len(X)}
