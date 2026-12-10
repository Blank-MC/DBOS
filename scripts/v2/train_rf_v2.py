"""NetraFlow: train Random Forest V2 (improved DDoS detection / generalization).

Design
------
* 21 CICFlowMeter-compatible features (the 7 V1 features + 14 more).
* Training pool = CICIDS2017 only. Labels BENIGN and DDoS are used; every
  other attack type (PortScan, DoS Hulk, Bot, Web Attacks, ...) is excluded
  and counted, never relabelled BENIGN.
* Fair comparison with V1: V1's exact test fold is reproduced from the
  original train_rf.py logic and BOTH models are scored on those identical
  rows (plus an identical held-out benign set from Monday).
* The held-out sets are never used for training or hyper-parameter tuning.
* Staged search, every experiment recorded:
    Stage A - n_estimators in {50,100,200,300,500} (5-fold grouped CV)
    Stage B - RandomizedSearchCV over max_depth / min_samples_split /
              min_samples_leaf / max_features / class_weight
* Grouped 5-fold CV: groups = identical 21-feature vectors, so duplicate
  flows can never straddle a fold. (Capture-grouped CV is impossible for the
  DDoS class: CICIDS2017 has DDoS in exactly one capture. Cross-capture
  generalisation is therefore measured on held-out captures instead.)
* CPU parallelism (n_jobs=-1), fixed seed 42.

Run:  python train_rf_v2.py
Reads:  datasets/*.parquet, models/random_forest.joblib (V1, for comparison)
Writes: models/random_forest_v2.joblib, models/rf_v2_metadata.json,
        rf_v2_results/{experiment_results.csv, summary_v2.txt,
        confusion_matrix_v2.csv, v1_vs_v2_internal.csv,
        feature_importance_v2.csv, predictions_e1_v2.csv}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2
from rf_v2_common import (
    LABELS, SCORING, batch_throughput, clean_labels, compute_metrics,
    fit_medians, numeric_frame, single_flow_latency_ms, transform, valid_rows,
)

SEED = 42
# Scripts live in <project>/scripts/, project root is one level up.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'rf_v2_results'

# BENIGN rows kept per non-DDoS capture (reproducible sub-sample, seed 42).
BENIGN_CAP_PER_CAPTURE = 80_000
# Capture held out entirely from V2 training -> identical-row FPR comparison.
HOLDOUT_CAPTURE = 'Monday-WorkingHours'
DDOS_CAPTURE = 'Friday-WorkingHours-Afternoon-DDos'

N_ESTIMATORS_SWEEP = [50, 100, 200, 300, 500]
SEARCH_ITER = 16
# Selection rule for stage B: keep candidates within this margin of the best
# mean CV macro-F1, then prefer the lowest false-positive rate.
F1_TOLERANCE = 1e-4


def log(msg: str = '') -> None:
    text = str(msg)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        # CICIDS2017 contains mojibake labels (e.g. "Web Attack ? Brute Force")
        # that the console codepage cannot represent.
        print(text.encode('ascii', 'replace').decode('ascii'), flush=True)


# --- data -----------------------------------------------------------------

def load_cicids2017() -> pd.DataFrame:
    files = sorted(DATA.glob('*.parquet'))
    if not files:
        raise SystemExit(f'No CICIDS2017 parquet files found in {DATA}')
    frames = []
    for path in files:
        df = pd.read_parquet(path, columns=list(FEATURES_V2) + ['Label'])
        df.columns = [c.strip() for c in df.columns]
        df['__capture'] = path.name.replace('.pcap_ISCX.csv.parquet', '')
        frames.append(df)
        log(f'  loaded {path.name}: {len(df):,} rows')
    return pd.concat(frames, ignore_index=True)


def reproduce_v1_split(friday: pd.DataFrame):
    """Rebuild the exact train/test fold used by train_rf.py (V1)."""
    X7 = numeric_frame(friday, FEATURES_V1)
    ok = valid_rows(X7)
    sub = X7[ok].reset_index(drop=True)
    y = friday.loc[ok, 'label'].reset_index(drop=True)
    groups = pd.util.hash_pandas_object(sub, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, test_pos = next(splitter.split(sub, y, groups))
    original_idx = friday.index.to_numpy()[ok.to_numpy()][test_pos]
    return original_idx, int((~ok).sum())


def prepare():
    """Return (pool, e1, e2, info). pool = training/CV data, e1/e2 held out."""
    log('Loading CICIDS2017 ...')
    df = load_cicids2017()
    df['label'] = clean_labels(df['Label'])

    unsupported = df['label'].isna()
    excluded_by_label = df.loc[unsupported, 'Label'].astype(str).str.strip().value_counts()
    df = df[~unsupported].copy()
    log(f'Rows total: {len(df) + int(unsupported.sum()):,} | '
        f'excluded unsupported attack labels: {int(unsupported.sum()):,}')
    for name, count in excluded_by_label.items():
        log(f'    excluded: {name[:45]:45s} {count:>9,}')

    X = numeric_frame(df, FEATURES_V2)
    y = df['label'].astype(str)
    ok21 = valid_rows(X)
    log(f'Rows with invalid V2 features (negative/non-finite): {int((~ok21).sum()):,}')

    # --- E1: V1's exact held-out fold (identical rows for both models)
    friday = df[df['__capture'] == DDOS_CAPTURE]
    e1_idx, invalid7 = reproduce_v1_split(friday)
    # Full-length mask over df (friday.index values are df index values).
    e1 = df.index.isin(e1_idx)
    log(f'E1 = V1 test fold: {int(e1.sum()):,} rows '
        f'(V1 dropped {invalid7} invalid rows before splitting)')

    # --- E2: entire Monday capture (benign only, never trained on)
    e2_mask = (df['__capture'] == HOLDOUT_CAPTURE) & ok21
    log(f'E2 = {HOLDOUT_CAPTURE} benign holdout: {int(e2_mask.sum()):,} rows')

    held_out = e1 | e2_mask

    # --- training pool
    pool_mask = ok21 & ~held_out
    pool = df[pool_mask].copy()
    pool_X = X[pool_mask].copy()
    pool_y = y[pool_mask].copy()

    # Drop any training row whose exact 21-vector also appears in E1/E2 so no
    # held-out vector can leak into training.
    held_hash = set(pd.util.hash_pandas_object(X[held_out], index=False).tolist())
    pool_hash = pd.util.hash_pandas_object(pool_X, index=False)
    leak = pool_hash.isin(held_hash).to_numpy()
    if leak.any():
        log(f'Excluded {int(leak.sum()):,} training rows whose exact feature '
            f'vector also occurs in a held-out set')
        pool, pool_X, pool_y = pool[~leak], pool_X[~leak], pool_y[~leak]

    # Reproducible BENIGN cap for the non-DDoS captures (keeps RAM modest).
    caps = []
    for cap, pos in pool['__capture'].value_counts().items():
        if cap == DDOS_CAPTURE:
            continue
        sel = (pool['__capture'] == cap) & (pool_y == 'BENIGN')
        n_ben = int(sel.sum())
        if n_ben > BENIGN_CAP_PER_CAPTURE:
            rng = np.random.RandomState(SEED)
            # Remove the EXCESS, keep a reproducible 80k sample.
            excess = n_ben - BENIGN_CAP_PER_CAPTURE
            pick = rng.choice(np.flatnonzero(sel.to_numpy()),
                              size=excess, replace=False)
            drop = np.zeros(len(pool), dtype=bool)
            drop[pick] = True
            pool, pool_X, pool_y = pool[~drop], pool_X[~drop], pool_y[~drop]
            caps.append(f'{cap}: BENIGN {n_ben:,} -> {BENIGN_CAP_PER_CAPTURE:,}')
    for line in caps:
        log(f'  cap  {line}')

    groups = pd.util.hash_pandas_object(pool_X, index=False).to_numpy()
    log(f'Training pool: {len(pool):,} rows | distinct 21-vectors: '
        f'{len(np.unique(groups)):,}')
    log('Pool label counts:\n' + pool_y.value_counts().to_string())

    e1_rows = df[e1]
    e1_X = X[e1 & ok21]
    e1_y = y[e1 & ok21]
    e2_X = X[e2_mask]
    e2_y = y[e2_mask]
    info = {
        'excluded_unsupported_labels': {k: int(v) for k, v in excluded_by_label.items()},
        'invalid_v2_rows': int((~ok21).sum()),
        'leakage_rows_removed': int(leak.sum()),
        'benign_caps': caps,
        'pool_rows': int(len(pool)),
        'e1_rows': int(len(e1_X)),
        'e2_rows': int(len(e2_X)),
    }
    return (pool_X, pool_y, groups), (e1_X, e1_y), (e2_X, e2_y), info


# --- experiments ----------------------------------------------------------

def make_estimator(n_estimators: int, params: dict) -> RandomForestClassifier:
    base = dict(n_estimators=n_estimators, random_state=SEED, n_jobs=1,
                max_depth=20, class_weight='balanced')
    base.update(params)
    return RandomForestClassifier(**base)


def run_stage_a(X, y, groups, log_rows):
    log('\n=== Stage A: n_estimators sweep (5-fold grouped CV) ===')
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y, groups))
    best = None
    for n in N_ESTIMATORS_SWEEP:
        t0 = perf_counter()
        res = cross_validate(make_estimator(n, {}), X, y, cv=splits,
                             scoring=SCORING, n_jobs=-1, return_estimator=False)
        dt = perf_counter() - t0
        f1 = res['test_f1_macro']
        fpr = res['test_fpr']
        auc = res['test_roc_auc']
        row = {
            'experiment_id': len(log_rows) + 1, 'stage': 'A_n_estimators',
            'n_estimators': n, 'max_depth': 20, 'min_samples_split': 2,
            'min_samples_leaf': 1, 'max_features': 'sqrt',
            'class_weight': 'balanced',
            'cv_f1_macro_mean': f1.mean(), 'cv_f1_macro_std': f1.std(),
            'cv_fpr_mean': fpr.mean(), 'cv_fpr_std': fpr.std(),
            'cv_roc_auc_mean': auc.mean(), 'cv_roc_auc_std': auc.std(),
            'fit_time_s': dt, 'notes': '5-fold grouped CV',
        }
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(RESULTS / 'experiment_results.csv',
                                      index=False)
        log(f"  n_estimators={n:4d}  f1_macro={f1.mean():.6f}±{f1.std():.6f}  "
            f"FPR={fpr.mean():.6f}  AUC={auc.mean():.6f}  ({dt:.1f}s)")
        if best is None or f1.mean() > best[1]:
            best = (n, f1.mean())
    log(f'  -> stage A best n_estimators = {best[0]}')
    return best[0], splits


def run_stage_b(X, y, groups, splits, n_estimators, log_rows):
    """16 random candidates, evaluated one by one with 5-fold grouped CV.

    A manual loop (instead of RandomizedSearchCV) so every finished candidate
    is appended to experiment_results.csv immediately: progress survives an
    interruption and each experiment stays individually reproducible.
    """
    log('\n=== Stage B: random search over tree hyper-parameters ===')
    dist = {
        'max_depth': [None, 10, 16, 20, 30, 40, 50],
        'min_samples_split': [2, 5, 10, 20, 50],
        'min_samples_leaf': [1, 2, 4, 8, 16],
        'max_features': ['sqrt', 0.5, 0.7, None],
        'class_weight': ['balanced', 'balanced_subsample', None],
    }
    rng = np.random.RandomState(SEED)
    candidates = [
        {k: v[int(rng.randint(len(v)))] for k, v in dist.items()}
        for _ in range(SEARCH_ITER)
    ]

    rows = []
    t0 = perf_counter()
    for i, params in enumerate(candidates, 1):
        tc = perf_counter()
        res = cross_validate(make_estimator(n_estimators, params), X, y,
                             cv=splits, scoring=SCORING, n_jobs=-1)
        dt_c = perf_counter() - tc
        f1 = res['test_f1_macro']
        fpr = res['test_fpr']
        auc_ = res['test_roc_auc']
        row = {
            'experiment_id': len(log_rows) + 1, 'stage': 'B_random_search',
            'n_estimators': n_estimators,
            'max_depth': params['max_depth'],
            'min_samples_split': params['min_samples_split'],
            'min_samples_leaf': params['min_samples_leaf'],
            'max_features': params['max_features'],
            'class_weight': params['class_weight'],
            'cv_f1_macro_mean': f1.mean(), 'cv_f1_macro_std': f1.std(),
            'cv_fpr_mean': fpr.mean(), 'cv_fpr_std': fpr.std(),
            'cv_roc_auc_mean': auc_.mean(), 'cv_roc_auc_std': auc_.std(),
            'fit_time_s': dt_c, 'notes': f'candidate {i}/{SEARCH_ITER}',
        }
        rows.append(row)
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(RESULTS / 'experiment_results.csv',
                                      index=False)
        log(f"  [{i:2d}/{SEARCH_ITER}] depth={str(params['max_depth']):>4s} "
            f"split={params['min_samples_split']:>2d} "
            f"leaf={params['min_samples_leaf']:>2d} "
            f"maxfeat={str(params['max_features']):>4s} "
            f"cw={str(params['class_weight']):>17s} | "
            f"f1={f1.mean():.6f} FPR={fpr.mean():.6f} AUC={auc_.mean():.6f} "
            f"({dt_c:.0f}s)")
    total = perf_counter() - t0

    f1s = np.asarray([r['cv_f1_macro_mean'] for r in rows])
    fprs = np.asarray([r['cv_fpr_mean'] for r in rows])
    best_f1 = f1s.max()
    eligible = np.flatnonzero(f1s >= best_f1 - F1_TOLERANCE)
    chosen = eligible[int(np.argmin(fprs[eligible]))]
    params = rows[chosen]
    log(f'  {len(rows)} candidates evaluated in {total:.1f}s')
    log(f'  best f1_macro={best_f1:.6f} | within {F1_TOLERANCE} of best: '
        f'{len(eligible)} candidates -> lowest FPR wins:')
    log(f'  chosen: depth={params["max_depth"]} split={params["min_samples_split"]} '
        f'leaf={params["min_samples_leaf"]} maxfeat={params["max_features"]} '
        f'cw={params["class_weight"]} (f1={f1s[chosen]:.6f}, '
        f'FPR={fprs[chosen]:.6f})')
    chosen_params = {k: params[k] for k in dist}
    return chosen_params, total


# --- evaluation -----------------------------------------------------------

def evaluate_pair(v1_model, v2_model, sets: dict, v2_medians) -> pd.DataFrame:
    rows = []
    for set_name, (X, y) in sets.items():
        for model_name, model in (('V1', v1_model), ('V2', v2_model)):
            if model_name == 'V2':
                arr = transform(X, FEATURES_V2, v2_medians)
            else:
                arr = X[FEATURES_V1].to_numpy(dtype=np.float64)
            pred = model.predict(arr)
            proba = None
            if hasattr(model, 'predict_proba'):
                classes = list(model.classes_)
                idx = classes.index('DDoS') if 'DDoS' in classes else 1
                proba = model.predict_proba(arr)[:, idx]
            m = compute_metrics(y.to_numpy(), pred, proba)
            m.update({'set': set_name, 'model': model_name})
            rows.append(m)
    return pd.DataFrame(rows)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    log('NetraFlow Random Forest V2 training')
    log('=' * 78)
    log(f'scikit-learn {sklearn.__version__} | seed {SEED} | '
        f'{len(FEATURES_V2)} features')

    (pool_X, pool_y, groups), (e1_X, e1_y), (e2_X, e2_y), info = prepare()

    # --- V1 reproduction check on its own test fold
    v1_model = joblib.load(MODELS / 'random_forest.joblib')
    v1_pred = v1_model.predict(e1_X[FEATURES_V1].to_numpy(dtype=np.float64))
    v1_e1 = compute_metrics(e1_y.to_numpy(), v1_pred)
    log(f"\nV1 reproduced on E1: acc={v1_e1['accuracy']:.4%} "
        f"macro-F1={v1_e1['f1_macro']:.4f} CM=[[{v1_e1['tn']},{v1_e1['fp']}],"
        f"[{v1_e1['fn']},{v1_e1['tp']}]]")
    expected_cm = (19539, 4, 17, 25589)
    got_cm = (v1_e1['tn'], v1_e1['fp'], v1_e1['fn'], v1_e1['tp'])
    if got_cm != expected_cm:
        log(f'  WARNING: V1 summary reported {expected_cm}, reproduction got '
            f'{got_cm}. Row alignment between CSV and parquet may differ.')

    # --- search stages
    log_rows = []
    n_est, splits = run_stage_a(pool_X, pool_y, groups, log_rows)
    params, search_time = run_stage_b(pool_X, pool_y, groups, splits, n_est,
                                      log_rows)

    # --- final model on the full training pool
    log('\n=== Final model ===')
    final_params = dict(params)
    model = make_estimator(n_est, final_params)
    t0 = perf_counter()
    model.fit(pool_X.to_numpy(dtype=np.float64), pool_y.to_numpy())
    train_time = perf_counter() - t0
    log(f'  fitted on {len(pool_X):,} rows in {train_time:.1f}s '
        f'-> n_estimators={n_est}, {final_params}')

    medians = fit_medians(pool_X)
    importance = pd.Series(model.feature_importances_,
                           index=FEATURES_V2).sort_values(ascending=False)

    # --- held-out evaluation (identical rows for V1 and V2)
    log('\n=== Held-out evaluation (identical rows for both models) ===')
    pairs = evaluate_pair(v1_model, model,
                          {'E1_friday_ddos_holdout': (e1_X, e1_y),
                           'E2_monday_benign_holdout': (e2_X, e2_y)},
                          medians)
    pairs.to_csv(RESULTS / 'v1_vs_v2_internal.csv', index=False)
    for _, r in pairs.iterrows():
        log(f"  {r['set']:28s} {r['model']}  acc={r['accuracy']:.4%} "
            f"macroF1={r['f1_macro']:.4f} FPR={r['fpr']:.6f} "
            f"recall_DDoS={r['recall_ddos']:.4f} AUC={r['roc_auc']:.4f}")

    v2_e1_pred = model.predict(transform(e1_X, FEATURES_V2, medians))
    cm = pd.DataFrame(confusion_matrix(e1_y.to_numpy(), v2_e1_pred,
                                       labels=LABELS),
                      index=LABELS, columns=LABELS)
    cm.to_csv(RESULTS / 'confusion_matrix_v2.csv')
    importance.rename('importance').to_csv(RESULTS / 'feature_importance_v2.csv')

    # --- performance measurements
    latency = single_flow_latency_ms(model, transform(e1_X, FEATURES_V2, medians))
    throughput = batch_throughput(model, transform(e1_X, FEATURES_V2, medians))
    log(f"  single-flow latency: mean={latency['mean_ms']:.3f} ms "
        f"median={latency['median_ms']:.3f} ms p95={latency['p95_ms']:.3f} ms")
    log(f"  batch throughput: {throughput['rows_per_s']:,.0f} flows/s "
        f"({throughput['rows']:,} rows in {throughput['seconds']:.3f}s)")

    # --- persist everything
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(RESULTS / 'experiment_results.csv', index=False)

    joblib.dump(model, MODELS / 'random_forest_v2.joblib')
    metadata = {
        'features': FEATURES_V2,
        'v1_features': FEATURES_V1,
        'labels': LABELS,
        'sklearn_version': sklearn.__version__,
        'seed': SEED,
        'dataset': 'CICIDS2017 (8 captures, machine_learning CSVs as parquet)',
        'hyperparameters': {'n_estimators': n_est, **final_params},
        'feature_medians': medians,
        'training_rows': int(len(pool_X)),
        'training_label_counts': {k: int(v) for k, v in pool_y.value_counts().items()},
        'held_out': {'E1': info['e1_rows'], 'E2': info['e2_rows']},
        'search': {'stage_a': N_ESTIMATORS_SWEEP, 'stage_b_iter': SEARCH_ITER,
                   'stage_b_seconds': round(search_time, 1),
                   'selection_rule': f'max mean CV macro-F1 within {F1_TOLERANCE}, '
                                     'then lowest FPR'},
        'data_info': info,
        'scope': 'BENIGN vs DDoS only; CICFlowMeter feature definitions',
        'train_time_s': round(train_time, 2),
        'latency_ms': latency,
        'batch_throughput': {'rows_per_s': round(throughput['rows_per_s'], 1)},
    }
    (MODELS / 'rf_v2_metadata.json').write_text(
        json.dumps(metadata, indent=2, default=str), encoding='utf-8')

    # --- summary
    e2_rows = pairs[pairs['set'] == 'E2_monday_benign_holdout']
    e1_rows = pairs[pairs['set'] == 'E1_friday_ddos_holdout']
    lines = [
        'NetraFlow Random Forest V2 (BENIGN vs DDoS)',
        '=' * 78,
        f'scikit-learn: {sklearn.__version__} | seed: {SEED} | features: {len(FEATURES_V2)}',
        f'Training pool: {len(pool_X):,} rows from CICIDS2017 '
        f'(DDoS capture + benign from 6 other captures)',
        f'Excluded unsupported attack labels: '
        f'{sum(info["excluded_unsupported_labels"].values()):,} rows '
        f'({", ".join(list(info["excluded_unsupported_labels"])[:6])}, ...)',
        f'Held out from training/tuning: E1={info["e1_rows"]:,} rows '
        f'(V1 test fold), E2={info["e2_rows"]:,} rows (Monday benign)',
        '',
        f'Experiments recorded: {len(log_rows)} '
        f'(stage A: {len(N_ESTIMATORS_SWEEP)}, stage B: {SEARCH_ITER})',
        f'Best hyper-parameters: n_estimators={n_est}, '
        + ', '.join(f'{k}={v}' for k, v in final_params.items()),
        f'Final training time: {train_time:.1f} s',
        '',
        'V1 vs V2 on IDENTICAL held-out rows:',
    ]
    for _, r in pairs.iterrows():
        lines.append(
            f"  {r['set']:28s} {r['model']}  acc={r['accuracy']:.4%}  "
            f"macroF1={r['f1_macro']:.4f}  weightedF1={r['f1_weighted']:.4f}  "
            f"FPR={r['fpr']:.6f}  FNR={r['fnr']:.6f}  "
            f"specificity={r['specificity']:.6f}  "
            f"recall_DDoS={r['recall_ddos']:.4f}  "
            f"precision_DDoS={r['precision_ddos']:.4f}  "
            f"AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}")
    lines += [
        '',
        'Confusion matrix V2 on E1 (rows actual, cols predicted):',
        cm.to_string(),
        '',
        f'Single-flow latency: mean {latency["mean_ms"]:.3f} ms, '
        f'median {latency["median_ms"]:.3f} ms, p95 {latency["p95_ms"]:.3f} ms',
        f'Batch throughput: {throughput["rows_per_s"]:,.0f} flows/s',
        '',
        'Feature importance (V2):',
        importance.to_string(),
        '',
        'LIMITATION: internal holdout within CICIDS2017; independent validation',
        'on CIC-DDoS2019 and captured PCAPs is reported in external results.',
        'Only BENIGN and DDoS are supported classes.',
    ]
    summary = '\n'.join(lines) + '\n'
    (RESULTS / 'summary_v2.txt').write_text(summary, encoding='utf-8')
    pd.DataFrame({'actual': e1_y.to_numpy(), 'predicted': v2_e1_pred}).to_csv(
        RESULTS / 'predictions_e1_v2.csv', index=False)

    log('\n' + summary)
    log(f'Saved: {MODELS / "random_forest_v2.joblib"}')
    log(f'Report: {RESULTS / "summary_v2.txt"}')
    log(f'Experiments: {RESULTS / "experiment_results.csv"}')


if __name__ == '__main__':
    main()
