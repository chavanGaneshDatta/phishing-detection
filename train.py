"""Train and evaluate a URL phishing classifier.

Evaluation uses a split grouped by registered domain, so no domain appears in both
training and test data. A random split would overstate performance because URLs
from the same domain are near-duplicates.

Usage:  python train.py [--data urls.csv] [--out phish_url_model.joblib]
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from features import FEATURE_NAMES, registered_domain, url_features

THRESHOLDS = (0.5, 0.7, 0.9)
ALPHAS = (1e-6, 2e-6, 1e-5)


def load(path):
    df = pd.read_csv(path).drop_duplicates('url').reset_index(drop=True)
    df['y'] = (df['label'] == 'bad').astype(int)
    df['group'] = df['url'].map(registered_domain)
    return df


def group_split(df, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, df['y'], groups=df['group']))
    return df.iloc[train_idx], df.iloc[test_idx]


def build_matrix(vec, urls, use_features, fit=False, mu=None, sd=None):
    text = vec.fit_transform(urls) if fit else vec.transform(urls)
    if not use_features:
        return text.tocsr(), None, None
    F = np.array([url_features(u) for u in urls], dtype=float)
    if fit:
        mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = csr_matrix((F - mu) / sd)
    return hstack([text, Z]).tocsr(), mu, sd


def make_model(alpha):
    return SGDClassifier(loss='log_loss', alpha=alpha, class_weight='balanced',
                         max_iter=30, tol=1e-4, random_state=42)


def metrics_at(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'threshold': thr,
        'precision': round(precision_score(y, pred, zero_division=0), 4),
        'recall': round(recall_score(y, pred, zero_division=0), 4),
        'false_positive_rate': round(fp / (fp + tn), 4),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }


def fit_and_score(train_df, eval_df, use_features, alpha):
    vec = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=5,
                          max_features=150_000, sublinear_tf=True)
    X_tr, mu, sd = build_matrix(vec, train_df['url'], use_features, fit=True)
    X_ev, _, _ = build_matrix(vec, eval_df['url'], use_features, mu=mu, sd=sd)
    clf = make_model(alpha).fit(X_tr, train_df['y'])
    return vec, mu, sd, clf, clf.predict_proba(X_ev)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='urls.csv')
    ap.add_argument('--out', default='phish_url_model.joblib')
    ap.add_argument('--metrics', default='metrics.json')
    args = ap.parse_args()

    df = load(args.data)
    dev, test = group_split(df, test_size=0.2, seed=42)
    train, val = group_split(dev, test_size=0.2, seed=7)
    print(f'rows={len(df)} train={len(train)} val={len(val)} test={len(test)}')
    print(f'test positives={int(test.y.sum())} ({test.y.mean():.1%})')

    results = {'split': {'train': len(train), 'val': len(val), 'test': len(test),
                         'test_positive_rate': round(float(test.y.mean()), 4),
                         'grouping': 'registered domain'}}

    # 1) Baseline: character n-grams only, no handcrafted features (same alpha grid).
    # 2) Full: n-grams + handcrafted features. Pick alpha on the validation split only.
    best = {}
    for name, use_feats in (('baseline_ngrams', False), ('full_ngrams_plus_features', True)):
        val_scores = {}
        for alpha in ALPHAS:
            _, _, _, _, s = fit_and_score(train, val, use_feats, alpha)
            from sklearn.metrics import roc_auc_score as auc
            val_scores[alpha] = auc(val['y'], s)
        chosen = max(val_scores, key=val_scores.get)
        best[name] = (use_feats, chosen)
        print(f'{name}: val AUC by alpha={ {a: round(v, 4) for a, v in val_scores.items()} } -> alpha={chosen}')

    results['validation_alpha_search'] = {}
    for name, (use_feats, alpha) in best.items():
        vec, mu, sd, clf, score = fit_and_score(
            pd.concat([train, val]), test, use_feats, alpha)
        results[name] = {
            'alpha': alpha,
            'roc_auc': round(roc_auc_score(test['y'], score), 4),
            'operating_points': [metrics_at(test['y'], score, t) for t in THRESHOLDS],
        }
        print(f'\n{name} (alpha={alpha}) ROC-AUC={results[name]["roc_auc"]}')
        for op in results[name]['operating_points']:
            print(json.dumps(op))

    # Ship the full model, retrained on train+val, with its feature config recorded.
    use_feats, alpha = best['full_ngrams_plus_features']
    vec, mu, sd, clf, _ = fit_and_score(pd.concat([train, val]), test.head(1), use_feats, alpha)
    joblib.dump({'vec': vec, 'clf': clf, 'mu': mu, 'sd': sd,
                 'feature_names': FEATURE_NAMES, 'alpha': alpha}, args.out)
    with open(args.metrics, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nsaved {args.out} and {args.metrics}')


if __name__ == '__main__':
    main()
