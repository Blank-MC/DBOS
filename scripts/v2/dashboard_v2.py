"""NetraFlow V2 dashboard: offline DDoS detection for CSV *and* PCAP/PCAPNG.

Run from the project folder:  python -m streamlit run dashboard_v2.py
Only loads the locally trained, trusted joblib models (V2 primary, V1 optional
comparison). The feature transform is identical to training (rf_v2_common).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from flow_extractor_v2 import FEATURES_V1, FEATURES_V2, extract_flows_df
from rf_v2_common import LABELS, clean_labels, transform

ROOT = Path(__file__).resolve().parents[2]


def load_engines():
    """Load V2 (required) and V1 (optional, for side-by-side comparison)."""
    v2_meta = json.loads(
        (ROOT / 'models' / 'rf_v2_metadata.json').read_text(encoding='utf-8'))
    v2 = joblib.load(ROOT / 'models' / 'random_forest_v2.joblib')
    if v2_meta.get('features') != FEATURES_V2:
        raise ValueError('V2 model and metadata do not match.')
    engines = {'V2': (v2, v2_meta)}
    v1_path = ROOT / 'models' / 'random_forest.joblib'
    if v1_path.exists():
        v1_meta = json.loads(
            (ROOT / 'models' / 'rf_metadata.json').read_text(encoding='utf-8'))
        v1 = joblib.load(v1_path)
        if list(v1.feature_names_in_) == FEATURES_V1:
            engines['V1'] = (v1, v1_meta)
    return engines


def analyze(frames: pd.DataFrame, engines, medians):
    """Score identical rows with V2 (and V1 when available)."""
    X = frames[FEATURES_V2].apply(pd.to_numeric, errors='coerce')
    nonfinite = ~np.isfinite(X.to_numpy(dtype=np.float64))
    imputed = int(nonfinite.any(axis=1).sum())
    out = pd.DataFrame({'source_row': np.arange(1, len(X) + 1)})

    v2, _ = engines['V2']
    arr = transform(X, FEATURES_V2, medians)
    t0 = perf_counter()
    out['pred_V2'] = v2.predict(arr)
    out['score_V2'] = v2.predict_proba(arr)[:, list(v2.classes_).index('DDoS')]
    seconds_v2 = perf_counter() - t0

    seconds_v1 = None
    if 'V1' in engines:
        v1, _ = engines['V1']
        arr7 = X[FEATURES_V1].to_numpy(dtype=np.float64)
        t0 = perf_counter()
        out['pred_V1'] = v1.predict(arr7)
        out['score_V1'] = v1.predict_proba(arr7)[:, list(v1.classes_).index('DDoS')]
        seconds_v1 = perf_counter() - t0

    if 'Label' in frames:
        out['actual'] = frames['Label'].astype(str).str.strip().to_numpy()
    for f in ('Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
              'Flow Packets/s', 'SYN Flag Count'):
        if f in X:
            out[f] = X[f].to_numpy()
    stats = {'rows': len(X), 'imputed': imputed,
             'seconds_v2': seconds_v2, 'seconds_v1': seconds_v1}
    return out, stats


def load_upload(upload, name: str) -> pd.DataFrame:
    """Accept a CICFlowMeter CSV or a PCAP/PCAPNG capture upload."""
    suffix = Path(name).suffix.lower()
    if suffix in ('.pcap', '.pcapng', '.cap'):
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.getvalue())
            tmp_path = Path(tmp.name)
        try:
            flows, _ = extract_flows_df(tmp_path, features=FEATURES_V2)
        finally:
            tmp_path.unlink(missing_ok=True)
        if flows.empty:
            raise ValueError('No IPv4 TCP/UDP flows with more than one packet '
                             'were found in the capture.')
        return flows
    # CSV
    data = pd.read_csv(upload, encoding='utf-8-sig',
                       usecols=lambda c: c.strip() in FEATURES_V2 + ['Label'])
    data.columns = data.columns.str.strip()
    missing = set(FEATURES_V2) - set(data.columns)
    if missing:
        raise ValueError('Missing CICFlowMeter features: '
                         + ', '.join(sorted(missing)))
    return data


def label_metrics(result: pd.DataFrame, pred_col: str):
    if 'actual' not in result:
        return None
    y = clean_labels(result['actual'])
    known = y.notna()
    if not known.any():
        return {'excluded': len(result), 'matrix': None}
    matrix = (pd.crosstab(y[known], result.loc[known, pred_col])
              .reindex(index=LABELS, columns=LABELS, fill_value=0))
    tn, fp, fn, tp = matrix.to_numpy().ravel()
    return {'excluded': int((~known).sum()), 'matrix': matrix,
            'accuracy': (tn + tp) / (tn + fp + fn + tp),
            'fpr': fp / (tn + fp) if tn + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None}


def main():
    import streamlit as st
    st.set_page_config(page_title='NetraFlow V2 | AI NIDS', page_icon='🛡️',
                       layout='wide')
    st.title('🛡️ NetraFlow V2')
    st.caption('AI-based Network Intrusion Detection | Random Forest V2 '
               '| Offline CSV & PCAP/PCAPNG analysis')
    st.warning('Prototype: detects BENIGN vs DDoS only. Other attacks are out '
               'of scope. A DDoS prediction is an alert, not confirmed evidence.')

    cached = st.cache_resource(load_engines)
    try:
        engines = cached()
    except Exception as exc:
        st.error(f'Could not load the local model: {exc}. Run train_rf_v2.py '
                 f'first using the same Python environment.')
        st.stop()
    medians = engines['V2'][1]['feature_medians']
    compare_v1 = 'V1' in engines

    with st.sidebar:
        st.header('Detection engine')
        st.success('Random Forest V2 loaded')
        hp = engines['V2'][1].get('hyperparameters', {})
        st.caption('Hyper-parameters: '
                   + ', '.join(f'{k}={v}' for k, v in hp.items()))
        st.caption('Training rows: '
                   f"{engines['V2'][1].get('training_rows', 0):,}")
        if compare_v1:
            st.info('V1 available - side-by-side comparison enabled.')
        st.write('Required features (21):')
        for feature in FEATURES_V2:
            st.write('• ' + feature)

    upload = st.file_uploader('Upload CICFlowMeter CSV or PCAP/PCAPNG',
                              type=['csv', 'pcap', 'pcapng', 'cap'])
    if upload is None:
        st.info('Upload a CSV with the 21 flow statistics, or a PCAP/PCAPNG '
                'capture (flows are extracted locally with Scapy). '
                'The Label column is optional.')
        return
    key = getattr(upload, 'file_id', (upload.name, upload.size))
    if st.button('Analyze network traffic', type='primary'):
        st.session_state.pop('netra_v2_result', None)
        try:
            with st.spinner('Extracting flows and analyzing...'):
                upload.seek(0)
                frames = load_upload(upload, upload.name)
                result, stats = analyze(frames, engines, medians)
            st.session_state['netra_v2_result'] = (key, result, stats)
        except Exception as exc:
            st.error(str(exc))
            return
    saved = st.session_state.get('netra_v2_result')
    if saved is None or saved[0] != key:
        return
    _, result, stats = saved

    counts = result['pred_V2'].value_counts().reindex(LABELS, fill_value=0)
    normal, ddos = (int(counts[x]) for x in LABELS)
    a, b, c, d = st.columns(4)
    a.metric('Analyzed flows', f"{stats['rows']:,}")
    b.metric('Predicted BENIGN', f'{normal:,}')
    c.metric('DDoS alerts (V2)', f'{ddos:,}')
    d.metric('Alert rate', f'{ddos / max(stats["rows"], 1):.2%}')
    st.caption(f"Rows with imputed features: {stats['imputed']:,} | "
               f"V2 batch time: {stats['seconds_v2']:.3f} s"
               + (f" | V1 batch time: {stats['seconds_v1']:.3f} s"
                  if stats['seconds_v1'] else ''))
    st.bar_chart(counts.rename('Flows'))

    if compare_v1 and 'pred_V1' in result:
        st.subheader('V1 vs V2 on the same flows')
        disagree = int((result['pred_V1'] != result['pred_V2']).sum())
        v1_alerts = int((result['pred_V1'] == 'DDoS').sum())
        x1, x2, x3 = st.columns(3)
        x1.metric('V1 alerts', f'{v1_alerts:,}')
        x2.metric('V2 alerts', f'{ddos:,}')
        x3.metric('Flows where models disagree', f'{disagree:,}')
        st.caption('Both models score identical rows. V1 uses 7 features, '
                   'V2 uses 21 CICFlowMeter features.')

    st.subheader('Detection results')
    st.caption('DDoS score is the Random Forest vote probability, not '
               'calibrated confidence.')
    only_alerts = st.checkbox('Show DDoS alerts only', value=True)
    pred_col = 'pred_V2'
    view = (result.loc[result[pred_col].eq('DDoS')] if only_alerts else result)
    view = view.sort_values('score_V2', ascending=False)
    st.dataframe(view.head(1000), use_container_width=True, hide_index=True)
    st.caption(f'Showing up to 1,000 of {len(view):,} matching flows.')

    eval_pairs = [('V2', 'pred_V2')]
    if 'pred_V1' in result:
        eval_pairs.append(('V1', 'pred_V1'))
    for name, col in eval_pairs:
        evaluation = label_metrics(result, col)
        if evaluation is None:
            st.info('No ground-truth labels supplied. Accuracy cannot be measured.')
            continue
        st.subheader(f'Evaluation against supplied labels ({name})')
        st.caption(f"Excluded unsupported/missing labels: "
                   f"{evaluation['excluded']:,}.")
        if evaluation['matrix'] is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Accuracy', f"{evaluation['accuracy']:.2%}")
            m2.metric('False positive rate',
                      'N/A' if evaluation['fpr'] is None
                      else f"{evaluation['fpr']:.4%}")
            m3.metric('DDoS recall',
                      'N/A' if evaluation['recall'] is None
                      else f"{evaluation['recall']:.2%}")
            m4.metric('DDoS precision',
                      'N/A' if evaluation['precision'] is None
                      else f"{evaluation['precision']:.2%}")
            st.dataframe(evaluation['matrix'], use_container_width=True)
            st.caption('Confusion matrix: actual labels in rows, predictions '
                       'in columns.')

    st.download_button('Download all detection results (CSV)',
                       result.to_csv(index=False).encode('utf-8'),
                       file_name='netraflow_v2_predictions.csv',
                       mime='text/csv')


if __name__ == '__main__':
    main()
