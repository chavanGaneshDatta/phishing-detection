"""Score URLs with the trained phishing classifier.

Usage:  python predict.py [--threshold 0.5] URL [URL ...]
Output: one line per URL: <score>  <PHISHING|ok>  <url>
"""
import argparse
import warnings

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from features import url_features


def load_model(path='phish_url_model.joblib'):
    return joblib.load(path)


def score(model, urls):
    """Return the probability that each URL is phishing or malicious."""
    text = model['vec'].transform(urls)
    F = (np.array([url_features(u) for u in urls], dtype=float) - model['mu']) / model['sd']
    X = hstack([text, csr_matrix(F)]).tocsr()
    return model['clf'].predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('urls', nargs='+')
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--model', default='phish_url_model.joblib')
    args = ap.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # silence sklearn version-mismatch warnings
        model = load_model(args.model)
        scores = score(model, args.urls)

    for url, p in zip(args.urls, scores):
        label = 'PHISHING' if p >= args.threshold else 'ok'
        print(f'{p:.3f}  {label:<8}  {url}')


if __name__ == '__main__':
    main()
