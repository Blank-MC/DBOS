"""NetraFlow MVP: offline CICFlowMeter CSV detection dashboard.
Run from the project folder: python -m streamlit run dashboard.py
Only load the locally trained, trusted joblib model.
"""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ['BENIGN', 'DDoS']


def load_engine():
    metadata = json.loads((ROOT / 'models' / 'rf_metadata.json').read_text(encoding='utf-8'))
    model = joblib.load(ROOT / 'models' / 'random_forest.joblib')
    features = metadata['features']
    if list(model.feature_names_in_) != features or set(model.classes_) != set(LABELS):
        raise ValueError('Model and metadata do not match.')
    return model, metadata


def analyze_csv(source, model, features):
    data = pd.read_csv(source, encoding='utf-8-sig',
                       usecols=lambda c: c.strip() in features + ['Label'])
    data.columns = data.columns.str.strip()
    missing = set(features) - set(data.columns)
    if missing:
        raise ValueError('Missing CICFlowMeter features: ' + ', '.join(sorted(missing)))
    if data.columns.duplicated().any():
        raise ValueError('Duplicate column names after trimming whitespace.')
    X = data[features].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(X).all(axis=1) & (X >= 0).all(axis=1)
    X = X.loc[valid]
    if X.empty:
        raise ValueError('No valid network flows found.')
    start = perf_counter()
    pred = model.predict(X)
    votes = model.predict_proba(X)[:, list(model.classes_).index('DDoS')]
    elapsed = perf_counter() - start
    results = pd.DataFrame({'source_row': X.index + 2, 'prediction': pred,
                            'ddos_score': votes})
    if 'Label' in data:
        results['actual'] = data.loc[valid, 'Label'].astype('string').str.strip().to_numpy()
    for feature in features:
        results[feature] = X[feature].to_numpy()
    stats = {'total': len(data), 'invalid': int((~valid).sum()), 'seconds': elapsed}
    return results, stats


def evaluate_labels(results):
    if 'actual' not in results:
        return None
    actual = results['actual'].astype('string').str.upper().map({'BENIGN': 'BENIGN', 'DDOS': 'DDoS'})
    known = actual.notna()
    if not known.any():
        return {'excluded': len(results), 'matrix': None}
    matrix = pd.crosstab(actual[known], results.loc[known, 'prediction']).reindex(index=LABELS, columns=LABELS, fill_value=0)
    tn, fp, fn, tp = matrix.to_numpy().ravel()
    return {'excluded': int((~known).sum()), 'matrix': matrix,
            'accuracy': (tn + tp) / (tn + fp + fn + tp),
            'fpr': fp / (tn + fp) if tn + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None}


def main():
    import streamlit as st
    st.set_page_config(page_title='NetraFlow | AI NIDS', page_icon='🛡️', layout='wide')
    st.title('🛡️ NetraFlow')
    st.caption('AI-based Network Intrusion Detection | Random Forest | Offline CSV analysis')
    st.warning('Prototype: detects BENIGN vs DDoS only. Other attacks and real-time capture are not supported yet. A DDoS prediction is an alert, not confirmed evidence of an attack.')
    cached_loader = st.cache_resource(load_engine)
    try:
        model, metadata = cached_loader()
    except Exception as exc:
        st.error(f'Could not load the local model: {exc}. Run train_rf.py first using the same Python environment.')
        st.stop()
    with st.sidebar:
        st.header('Detection engine')
        st.success('Random Forest loaded')
        st.caption('Training capture: ' + str(metadata.get('dataset', 'Unknown')))
        st.write('Required CICFlowMeter features:')
        for feature in metadata['features']:
            st.write('• ' + feature)
        st.info('Mistral threat explanations and PCAP ingestion are planned, not active.')
    upload = st.file_uploader('Upload CICFlowMeter CSV', type=['csv'])
    if upload is None:
        st.info('Upload a CSV containing the seven required flow statistics. The Label column is optional.')
        return
    key = getattr(upload, 'file_id', (upload.name, upload.size))
    if upload.name == metadata.get('dataset'):
        st.warning('This is the original training capture. Results are not an independent evaluation.')
    if st.button('Analyze network traffic', type='primary'):
        st.session_state.pop('netra_result', None)
        try:
            with st.spinner('Analyzing network flows...'):
                upload.seek(0)
                result, stats = analyze_csv(upload, model, metadata['features'])
            st.session_state['netra_result'] = (key, result, stats)
        except Exception as exc:
            st.error(str(exc))
            return
    saved = st.session_state.get('netra_result')
    if saved is None or saved[0] != key:
        return
    _, result, stats = saved
    counts = result['prediction'].value_counts().reindex(LABELS, fill_value=0)
    normal, ddos = (int(counts[x]) for x in LABELS)
    a, b, c, d = st.columns(4)
    a.metric('Analyzed flows', f'{len(result):,}')
    b.metric('Predicted BENIGN', f'{normal:,}')
    c.metric('DDoS alerts', f'{ddos:,}')
    d.metric('Alert rate', f'{ddos / len(result):.2%}')
    st.caption(f"Excluded invalid rows: {stats['invalid']:,} | Batch model time: {stats['seconds']:.3f} s (not end-to-end latency)")
    st.bar_chart(counts.rename('Flows'))
    st.subheader('Detection results')
    st.caption('DDoS score is the Random Forest vote probability, not calibrated confidence. Source row refers to the input CSV row, not a packet ID.')
    only_alerts = st.checkbox('Show DDoS alerts only', value=True)
    view = result.loc[result['prediction'].eq('DDoS')] if only_alerts else result
    view = view.sort_values('ddos_score', ascending=False)
    st.dataframe(view.head(1000), use_container_width=True, hide_index=True)
    st.caption(f'Showing up to 1,000 of {len(view):,} matching flows. Download includes all analyzed flows.')
    evaluation = evaluate_labels(result)
    if evaluation is not None:
        st.subheader('Evaluation against supplied labels')
        st.caption(f"Excluded unsupported/missing labels: {evaluation['excluded']:,}. Metrics depend on the quality of supplied labels.")
        if evaluation['matrix'] is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric('Accuracy', f"{evaluation['accuracy']:.2%}")
            m2.metric('False positive rate', 'N/A' if evaluation['fpr'] is None else f"{evaluation['fpr']:.2%}")
            m3.metric('DDoS recall', 'N/A' if evaluation['recall'] is None else f"{evaluation['recall']:.2%}")
            st.dataframe(evaluation['matrix'], use_container_width=True)
            st.caption('Confusion matrix: actual labels in rows, predictions in columns.')
        else:
            st.info('No supported ground-truth labels. Evaluation metrics are unavailable.')
    else:
        st.info('No ground-truth labels supplied. Accuracy cannot be measured.')
    st.download_button('Download all detection results (CSV)', result.to_csv(index=False).encode('utf-8'),
                       file_name='netraflow_predictions.csv', mime='text/csv')


if __name__ == '__main__':
    main()
