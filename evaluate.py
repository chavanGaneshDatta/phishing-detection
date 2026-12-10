"""Detailed evaluation of the URL classifier on the domain-grouped held-out test set.

Reproduces the exact test split used in train.py (same seeds), so results are
comparable. Writes eval_report.json and prints a summary.

Usage:  python evaluate.py [--model phish_url_model.joblib] [--boot 1000]
"""
import argparse, json, warnings
import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score)
from train import load, group_split, THRESHOLDS
from predict import score

THR_GRID = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]


def point_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'threshold': thr,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall_tpr': tp / (tp + fn) if tp + fn else 0.0,
        'false_positive_rate': fp / (fp + tn) if fp + tn else 0.0,
        'false_negative_rate': fn / (fn + tp) if fn + tp else 0.0,
        'f1': f1_score(y, pred, zero_division=0),
        'accuracy': accuracy_score(y, pred),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'confusion': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    }


def bootstrap_ci(y, s, thr, n, seed=0):
    rng = np.random.default_rng(seed)
    aucs, fprs, precs, recs = [], [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yi, si = y[i], s[i]
        if yi.min() == yi.max():
            continue
        m = point_metrics(yi, si, thr)
        aucs.append(roc_auc_score(yi, si)); fprs.append(m['false_positive_rate'])
        precs.append(m['precision']); recs.append(m['recall_tpr'])
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {'roc_auc_95ci': ci(aucs), 'fpr_95ci': ci(fprs),
            'precision_95ci': ci(precs), 'recall_95ci': ci(recs)}


def slice_report(df, s, thr):
    """Performance by URL characteristic, to show where the model fails."""
    slices = {
        'has_query_string': df.url.str.contains(r'\?', regex=True).values,
        'no_query_string': ~df.url.str.contains(r'\?', regex=True).values,
        'has_path': df.url.str.contains('/', regex=False).values,
        'raw_ip_host': df.url.str.match(r'^(https?://)?\d{1,3}(\.\d{1,3}){3}').values,
        'length_gt_100': (df.url.str.len() > 100).values,
        'length_le_100': (df.url.str.len() <= 100).values,
    }
    y = df.y.values
    out = {}
    for name, mask in slices.items():
        if mask.sum() < 30 or y[mask].min() == y[mask].max():
            out[name] = {'n': int(mask.sum()), 'note': 'too few or single-class, skipped'}
            continue
        m = point_metrics(y[mask], s[mask], thr)
        out[name] = {'n': int(mask.sum()), 'positive_rate': round(float(y[mask].mean()), 4),
                     'fpr': round(float(m['false_positive_rate']), 4), 'recall': round(float(m['recall_tpr']), 4),
                     'precision': round(float(m['precision']), 4), 'roc_auc': round(float(roc_auc_score(y[mask], s[mask])), 4)}
        if mask.sum() and (y[mask] == 0).sum() < 30:
            out[name]['note'] = f'only {int((y[mask]==0).sum())} negatives: FPR is unreliable'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='phish_url_model.joblib')
    ap.add_argument('--data', default='urls.csv')
    ap.add_argument('--boot', type=int, default=500)
    args = ap.parse_args()

    df = load(args.data)
    dev, test = group_split(df, test_size=0.2, seed=42)
    _, _ = group_split(dev, test_size=0.2, seed=7)  # same split as train.py (kept for parity)
    test = test.reset_index(drop=True)
    y = test.y.values

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = joblib.load(args.model)
        s = score(model, test.url.tolist())

    prec, rec, _thr = precision_recall_curve(y, s)
    report = {
        'test_n': int(len(y)), 'test_positives': int(y.sum()),
        'test_positive_rate': round(float(y.mean()), 4),
        'roc_auc': round(roc_auc_score(y, s), 4),
        'pr_auc_average_precision': round(average_precision_score(y, s), 4),
        'baseline_pr_auc_random': round(float(y.mean()), 4),
        'operating_points': [point_metrics(y, s, t) for t in THR_GRID],
        'bootstrap_0.7': bootstrap_ci(y, s, 0.7, args.boot),
        'bootstrap_0.5': bootstrap_ci(y, s, 0.5, args.boot),
        'slices_at_0.7': slice_report(test, s, 0.7),
    }
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1s[:-1]))
    report['best_f1_threshold'] = {'threshold': round(float(_thr[i]), 4), 'f1': round(float(f1s[i]), 4)}
    report['_note'] = ('Bootstrap CIs resample the test set with replacement. '
                       'Slices are not mutually exclusive.')

    with open('eval_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print(f"n={report['test_n']} positives={report['test_positives']} ({report['test_positive_rate']:.1%})")
    print(f"ROC-AUC={report['roc_auc']}  PR-AUC={report['pr_auc_average_precision']} (random={report['baseline_pr_auc_random']})")
    print(f"{'thr':>5} {'prec':>6} {'recall':>6} {'FPR':>6} {'FNR':>6} {'F1':>6} {'acc':>6} {'balacc':>6}   TP/FP/FN/TN")
    for p in report['operating_points']:
        c = p['confusion']
        print(f"{p['threshold']:>5} {p['precision']:>6.3f} {p['recall_tpr']:>6.3f} {p['false_positive_rate']:>6.3f} "
              f"{p['false_negative_rate']:>6.3f} {p['f1']:>6.3f} {p['accuracy']:>6.3f} {p['balanced_accuracy']:>6.3f}   "
              f"{c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}")
    print('\n95% bootstrap CIs at 0.7:', json.dumps(report['bootstrap_0.7']))
    print('\nSlices at 0.7:')
    for k, v in report['slices_at_0.7'].items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
