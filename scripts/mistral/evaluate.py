"""Evaluate NetraFlow on labeled JSONL and test source-IP sensitivity.
Usage: python evaluate.py --file cidds_flows_100.jsonl
Optional: --limit 12 (quick test), --uniform (extra stress test).
Uses the existing run_nids.py without modifying its inference method.
"""
import argparse
import csv
import ipaddress
import json
import re
import time
from collections import Counter
from pathlib import Path

LABELS = ("normal", "attacker", "victim")
SOURCE = re.compile(r"(Source IP:\s*)([^,]+)")


def get_source(flow):
    m = SOURCE.search(flow)
    if not m:
        raise ValueError(f"Missing Source IP: {flow}")
    return m.group(2).strip()


def replace_source(flow, new):
    return SOURCE.sub(lambda m: m.group(1) + new, flow, count=1)


def make_mapping(rows):
    mapping = {}
    for src in sorted({get_source(r['input']) for r in rows}):
        try:
            addr = ipaddress.IPv4Address(src)
        except ipaddress.AddressValueError:
            if not re.fullmatch(r"\d+_\d+", src):
                raise ValueError(f"Unsupported source identifier: {src}")
            # Preserve the dataset's numeric_identifier shape, but change identity.
            a, b = src.split('_')
            new_a = str(10 ** (len(a)-1) + (int(a) - 10 ** (len(a)-1) + 321) % (9 * 10 ** (len(a)-1)))
            mapping[src] = new_a + '_' + b
        else:
            # Documentation-only IP ranges; unique and consistent per original host.
            i = sum('.' in v for v in mapping.values())
            if i >= 254:
                raise ValueError('Too many IPv4 hosts for this test script')
            mapping[src] = f'192.0.2.{i+1}'
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('Remapping collision')
    return mapping


def metrics(gold, pred):
    cm = Counter(zip(gold, pred))
    n = len(gold)
    lines = [f'Accuracy: {sum(cm[c,c] for c in LABELS)}/{n} = {sum(cm[c,c] for c in LABELS)/n:.2%}',
             'Class       Precision   Recall   F1-score   Support']
    f1s = []
    for c in LABELS:
        tp = cm[c,c]
        support = sum(cm[c,k] for k in LABELS)
        predicted = sum(cm[k,c] for k in LABELS)
        p = tp / predicted if predicted else 0.0
        r = tp / support if support else 0.0
        f = 2*p*r/(p+r) if p+r else 0.0
        f1s.append(f)
        lines.append(f'{c:10} {p:9.3f} {r:8.3f} {f:10.3f} {support:9}')
    lines += [f'Macro F1: {sum(f1s)/len(f1s):.3f}', 'Confusion matrix (actual rows, predicted columns):',
              '             ' + ' '.join(f'{c:>9}' for c in LABELS)]
    for c in LABELS:
        lines.append(f'{c:12} ' + ' '.join(f'{cm[c,k]:9}' for k in LABELS))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--file', default='cidds_flows_100.jsonl')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--uniform', action='store_true', help='Also replace every source with one common IPv4 address')
    ap.add_argument('--out', default='evaluation_results')
    args = ap.parse_args()
    with open(args.file, encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit is not None:
        if args.limit < 1:
            ap.error('--limit must be positive')
        rows = rows[:args.limit]
    if not rows or any(r.get('output') not in LABELS or not isinstance(r.get('input'), str) for r in rows):
        ap.error('Expected nonempty JSONL with input and output (normal/attacker/victim).')
    mapping = make_mapping(rows)
    from run_nids import load, classify
    print(f'Loaded {len(rows)} labeled flows. Loading model once...', flush=True)
    start = time.perf_counter()
    tok, model = load(use_4bit=True)
    loading = time.perf_counter() - start
    print(f'Model device: {getattr(model, "device", "unknown")}', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conditions = ['original', 'remapped'] + (['uniform_ip'] if args.uniform else [])
    records = {c: [] for c in conditions}
    gold = [r['output'] for r in rows]
    fields = ['row', 'condition', 'actual', 'prediction', 'correct', 'source_original', 'source_test', 'latency_ms'] + [f'score_{c}' for c in LABELS] + ['input']
    with (out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for condition in conditions:
            print(f'\n--- {condition} ---', flush=True)
            for i, r in enumerate(rows, 1):
                src = get_source(r['input'])
                new = src if condition == 'original' else mapping[src] if condition == 'remapped' else '198.51.100.1'
                flow = r['input'] if condition == 'original' else replace_source(r['input'], new)
                t = time.perf_counter()
                pred, scores = classify(tok, model, flow)
                elapsed = (time.perf_counter()-t)*1000
                if pred not in LABELS:
                    raise ValueError(f'Unexpected prediction {pred}')
                rec = dict(row=i, condition=condition, actual=r['output'], prediction=pred, correct=int(pred==r['output']), source_original=src, source_test=new, latency_ms=round(elapsed,3), input=flow)
                rec.update({f'score_{c}': scores[c] for c in LABELS})
                writer.writerow(rec)
                f.flush()
                records[condition].append(rec)
                print(f'[{i}/{len(rows)}] {pred:8} expected={r["output"]:8} {"OK" if pred==r["output"] else "MISS"}', flush=True)
    report = [f'NetraFlow evaluation | {len(rows)} flows', f'Model loading: {loading:.2f}s | device: {getattr(model,"device","unknown")}',
              'Remapped: change source identity consistently; preserve IPv4 vs numeric_identifier format.',
              'Modified samples retain original labels by assumption; this is a sensitivity test, NOT independent validation.',
              'Precision/recall with zero denominator reported as 0. Macro F1 includes all three labels.']
    original = [r['prediction'] for r in records['original']]
    for condition in conditions:
        recs = records[condition]
        pred = [r['prediction'] for r in recs]
        report += ['', f'=== {condition} ==='] + metrics(gold, pred)
        report.append(f'Mean classification latency: {sum(r["latency_ms"] for r in recs)/len(recs):.2f} ms/flow (excludes loading)')
        if condition != 'original':
            changed = sum(a!=b for a,b in zip(original,pred))
            report.append(f'Prediction changes vs original: {changed}/{len(rows)} = {changed/len(rows):.2%}')
    summary = '\n'.join(report)+'\n'
    (out/'summary.txt').write_text(summary, encoding='utf-8')
    print('\n'+summary, flush=True)
    print(f'Reports saved in: {out.resolve()}')


if __name__ == '__main__':
    main()
