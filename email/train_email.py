"""Phishing email text classifier.

Expects a CSV with a text column and a label column. Labels may be 0/1 or
'phishing'/'legitimate' style strings; 'phish', 'spam', '1', 'true' count as positive.

Usage:  python train_email.py --data emails.csv --text-col body --label-col label
"""
import argparse, json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

POSITIVE = {'1', 'true', 'phish', 'phishing', 'spam', 'malicious', 'bad'}


def load(path, text_col, label_col):
    df = pd.read_csv(path).dropna(subset=[text_col, label_col])
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    y = df[label_col].astype(str).str.strip().str.lower().isin(POSITIVE).astype(int)
    return df[text_col].astype(str), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--text-col', default='text')
    ap.add_argument('--label-col', default='label')
    ap.add_argument('--out', default='phish_email_model.joblib')
    ap.add_argument('--metrics', default='email_metrics.json')
    args = ap.parse_args()

    X, y = load(args.data, args.text_col, args.label_col)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                          sublinear_tf=True, stop_words=None)
    A_tr = vec.fit_transform(X_tr)
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced')
    clf.fit(A_tr, y_tr)
    score = clf.predict_proba(vec.transform(X_te))[:, 1]

    out = {'n_train': len(y_tr), 'n_test': len(y_te),
           'test_positive_rate': round(float(y_te.mean()), 4),
           'roc_auc': round(roc_auc_score(y_te, score), 4), 'operating_points': []}
    for thr in (0.5, 0.7, 0.9):
        pred = (score >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        out['operating_points'].append({
            'threshold': thr,
            'precision': round(precision_score(y_te, pred, zero_division=0), 4),
            'recall': round(recall_score(y_te, pred, zero_division=0), 4),
            'false_positive_rate': round(fp / (fp + tn), 4) if (fp + tn) else None,
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)})
    print(json.dumps(out, indent=2))
    joblib.dump({'vec': vec, 'clf': clf}, args.out)
    with open(args.metrics, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
