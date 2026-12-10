"""NetraFlow: V1 vs V2 comparison charts (same held-out rows).

Inputs (produced by train_rf_v2.py and evaluate_v2_external.py):
  rf_v2_results/v1_vs_v2_internal.csv, external_v1_vs_v2.csv,
  external_per_subtype.csv, feature_importance_v2.csv,
  experiment_results.csv, external_scores.csv.gz, models/*.joblib

Writes PNG charts to rf_v2_results/charts/.

Run: python make_charts_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2
from rf_v2_common import transform

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'rf_v2_results'
CHARTS = RESULTS / 'charts'
SEED = 42

C_V1, C_V2 = '#888888', '#1f77b4'   # grey = V1, blue = V2


def log(msg: str = '') -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(str(msg).encode('ascii', 'replace').decode('ascii'), flush=True)


def e1_scores():
    """Reproduce V1's held-out fold and score BOTH models on those rows."""
    import train_rf_v2 as t
    df = pd.read_parquet(
        ROOT / 'datasets' / 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet',
        columns=list(FEATURES_V2) + ['Label'])
    df.columns = [c.strip() for c in df.columns]
    df['label'] = t.clean_labels(df['Label'])
    df = df[df['label'].notna()]
    X = t.numeric_frame(df, FEATURES_V2)
    ok = t.valid_rows(X)
    e1_idx, _ = t.reproduce_v1_split(df)
    mask = df.index.isin(e1_idx) & ok
    X, y = X[mask], df.loc[mask, 'label'].astype(str)
    binary = y.to_numpy()

    v1 = joblib.load(ROOT / 'models' / 'random_forest.joblib')
    v2 = joblib.load(ROOT / 'models' / 'random_forest_v2.joblib')
    medians = json.loads(
        (ROOT / 'models' / 'rf_v2_metadata.json').read_text(encoding='utf-8')
    )['feature_medians']
    s1 = v1.predict_proba(X[FEATURES_V1].to_numpy(dtype=np.float64))[
        :, list(v1.classes_).index('DDoS')]
    s2 = v2.predict_proba(transform(X, FEATURES_V2, medians))[
        :, list(v2.classes_).index('DDoS')]
    return binary, s1, s2


def save(fig, name):
    path = CHARTS / name
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    log(f'  wrote {path.name}')


def grouped_bars(ax, metrics, v1_vals, v2_vals, title, fmt='{:.4f}',
                 rotation=0, log_y=False):
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, v1_vals, w, label='V1', color=C_V1)
    b2 = ax.bar(x + w / 2, v2_vals, w, label='V2', color=C_V2)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=rotation, ha='right' if rotation else 'center')
    ax.set_title(title)
    ax.legend()
    if log_y:
        ax.set_yscale('log')
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(fmt.format(r.get_height()),
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha='center', va='bottom', fontsize=7)
    ax.grid(axis='y', alpha=0.3)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    CHARTS.mkdir(parents=True, exist_ok=True)
    log('Generating V1 vs V2 charts ...')

    internal = pd.read_csv(RESULTS / 'v1_vs_v2_internal.csv')
    external = pd.read_csv(RESULTS / 'external_v1_vs_v2.csv')
    subtype = pd.read_csv(RESULTS / 'external_per_subtype.csv')
    importance = pd.read_csv(RESULTS / 'feature_importance_v2.csv')
    experiments = pd.read_csv(RESULTS / 'experiment_results.csv')

    # ---- 1. internal held-out metrics (E1) -----------------------------
    e1 = internal[internal['set'] == 'E1_friday_ddos_holdout'].set_index('model')
    e2 = internal[internal['set'] == 'E2_monday_benign_holdout'].set_index('model')
    metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'recall_ddos',
               'precision_ddos', 'specificity']
    labels = ['Accuracy', 'Macro F1', 'Weighted F1', 'Recall DDoS',
              'Precision DDoS', 'Specificity']
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    grouped_bars(axes[0], labels,
                 [e1.loc['V1', m] for m in metrics],
                 [e1.loc['V2', m] for m in metrics],
                 'Held-out E1: V1 test fold (identical rows, both models)',
                 rotation=25)
    axes[0].set_ylim(0.9, 1.005)
    fpr_metrics = ['FPR', 'FNR']
    grouped_bars(axes[1], fpr_metrics,
                 [e1.loc['V1', 'fpr'], e1.loc['V1', 'fnr']],
                 [e1.loc['V2', 'fpr'], e1.loc['V2', 'fnr']],
                 'E1 error rates (lower is better)', fmt='{:.5f}', log_y=True)
    save(fig, '01_v1_vs_v2_internal_e1.png')

    # ---- 2. held-out benign capture (E2) --------------------------------
    fig, ax = plt.subplots(figsize=(8, 5.5))
    grouped_bars(ax, ['FPR on 529k benign flows', 'Specificity'],
                 [e2.loc['V1', 'fpr'], e2.loc['V1', 'specificity']],
                 [e2.loc['V2', 'fpr'], e2.loc['V2', 'specificity']],
                 'Held-out E2: entire Monday capture (benign only)',
                 fmt='{:.5f}')
    ax.set_yscale('log')
    save(fig, '02_v1_vs_v2_e2_benign_fpr.png')

    # ---- 3. external CIC-DDoS2019 ---------------------------------------
    ext = external.set_index('model')
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    grouped_bars(axes[0], labels,
                 [ext.loc['V1', m] for m in metrics],
                 [ext.loc['V2', m] for m in metrics],
                 'External: CIC-DDoS2019 pooled (identical rows)',
                 rotation=25)
    grouped_bars(axes[1], ['FPR', 'FNR'],
                 [ext.loc['V1', 'fpr'], ext.loc['V1', 'fnr']],
                 [ext.loc['V2', 'fpr'], ext.loc['V2', 'fnr']],
                 'External error rates (lower is better)',
                 fmt='{:.5f}', log_y=True)
    save(fig, '03_v1_vs_v2_external_cicddos2019.png')

    # ---- 4. per-attack-subtype detection --------------------------------
    pivot = subtype.pivot(index='subtype', columns='model',
                          values='detected_as_ddos').sort_values('V2')
    counts = subtype[subtype['model'] == 'V2'].set_index('subtype')['rows']
    x = np.arange(len(pivot))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w / 2, pivot['V1'], w, label='V1', color=C_V1)
    ax.bar(x + w / 2, pivot['V2'], w, label='V2', color=C_V2)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i}\n(n={counts[i]:,})' for i in pivot.index],
                       fontsize=8)
    ax.set_ylabel('Fraction detected as DDoS')
    ax.set_ylim(0, 1.08)
    ax.set_title('External: per-attack-subtype detection rate (CIC-DDoS2019)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for i, sub in enumerate(pivot.index):
        ax.annotate(f"{pivot['V1'][sub]:.3f}", (i - w / 2, pivot['V1'][sub]),
                    ha='center', va='bottom', fontsize=7)
        ax.annotate(f"{pivot['V2'][sub]:.3f}", (i + w / 2, pivot['V2'][sub]),
                    ha='center', va='bottom', fontsize=7)
    save(fig, '04_per_subtype_detection.png')

    # ---- 5. confusion matrices on E1 ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model in zip(axes, ('V1', 'V2')):
        row = e1.loc[model]
        cm = np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]])
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks([0, 1], ['Pred BENIGN', 'Pred DDoS'])
        ax.set_yticks([0, 1], ['Actual BENIGN', 'Actual DDoS'])
        ax.set_title(f'{model} confusion matrix (E1)')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                        color='black' if cm[i, j] < cm.max() * 0.6 else 'white',
                        fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, '05_confusion_matrices_e1.png')

    # ---- 6. ROC / PR curves --------------------------------------------
    log('  scoring E1 for ROC/PR curves ...')
    y_e1, s1_e1, s2_e1 = e1_scores()
    yb_e1 = (y_e1 == 'DDoS').astype(int)

    ext_scores = pd.read_csv(RESULTS / 'external_scores.csv.gz')
    yb_ext = (ext_scores['actual'] == 'DDoS').astype(int).to_numpy()
    s1_ext = ext_scores['score_v1'].to_numpy()
    s2_ext = ext_scores['score_v2'].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for row, (yb, s1, s2, title) in enumerate([
            (yb_e1, s1_e1, s2_e1, 'E1: V1 test fold'),
            (yb_ext, s1_ext, s2_ext, 'External: CIC-DDoS2019')]):
        for col, (fn, name) in enumerate([
                (roc_curve, 'ROC'), (precision_recall_curve, 'PR')]):
            ax = axes[row][col]
            for score, label, color in ((s1, 'V1', C_V1), (s2, 'V2', C_V2)):
                if fn is roc_curve:
                    fpr, tpr, _ = fn(yb, score)
                    ax.plot(fpr, tpr, color=color,
                            label=f'{label} (AUC={auc(fpr, tpr):.4f})')
                    ax.plot([0, 1], [0, 1], '--', color='lightgrey')
                    ax.set_xlabel('False positive rate')
                    ax.set_ylabel('True positive rate')
                else:
                    prec, rec, _ = fn(yb, score)
                    ax.plot(rec, prec, color=color,
                            label=f'{label} (AP={auc(rec, prec):.4f})')
                    ax.set_xlabel('Recall')
                    ax.set_ylabel('Precision')
            ax.set_title(f'{name} curve - {title}')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
    save(fig, '06_roc_pr_curves.png')

    # ---- 7. hyper-parameter experiments ---------------------------------
    stage_a = experiments[experiments['stage'] == 'A_n_estimators']
    stage_b = experiments[experiments['stage'] == 'B_random_search']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    ax.plot(stage_a['n_estimators'], stage_a['cv_f1_macro_mean'], 'o-',
            color=C_V2, label='CV macro-F1')
    ax.set_xlabel('n_estimators')
    ax.set_ylabel('5-fold CV macro-F1')
    ax.set_title(f'Stage A: tree-count sweep ({len(stage_a)} experiments)')
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(stage_a['n_estimators'], stage_a['cv_fpr_mean'], 's--',
             color=C_V1, label='CV FPR')
    ax2.set_ylabel('5-fold CV FPR')
    ax.legend(loc='center left')
    ax2.legend(loc='center right')

    ax = axes[1]
    # max_depth=None / class_weight=None arrive as NaN when re-read from CSV
    depths = [0 if (not isinstance(d, (int, float)) or np.isnan(d)) else int(d)
              for d in stage_b['max_depth']]
    sc = ax.scatter(stage_b['cv_fpr_mean'], stage_b['cv_f1_macro_mean'],
                    c=depths,
                    cmap='viridis', s=60, edgecolor='k')
    best = stage_b.loc[stage_b['cv_f1_macro_mean'].idxmax()]
    ax.scatter([best['cv_fpr_mean']], [best['cv_f1_macro_mean']], s=180,
               facecolor='none', edgecolor='red', linewidth=2,
               label='best macro-F1')
    ax.set_xlabel('5-fold CV FPR (lower better)')
    ax.set_ylabel('5-fold CV macro-F1')
    ax.set_title(f'Stage B: {len(stage_b)} random-search candidates')
    fig.colorbar(sc, ax=ax, label='max_depth (0 = None)')
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, '07_hyperparameter_experiments.png')

    # ---- 8. feature importance ------------------------------------------
    # importance CSV was written from a Series: first column holds feature names
    if 'feature' not in importance.columns:
        importance = importance.rename(
            columns={importance.columns[0]: 'feature'})
    imp = importance.sort_values('importance')
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(imp['feature'], imp['importance'], color=C_V2)
    ax.set_title('Random Forest V2 feature importance (21 features)')
    ax.set_xlabel('Gini importance')
    ax.grid(axis='x', alpha=0.3)
    save(fig, '08_feature_importance_v2.png')

    log(f'\nAll charts written to {CHARTS}')


if __name__ == '__main__':
    main()
