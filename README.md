# Phishing Detection: URL and Email Classifiers

Machine-learning classifiers that flag phishing and malicious URLs, plus a
pipeline for phishing email text.

## Results

### URL classifier

Held-out test set: 88,932 URLs (15.1% malicious), split by registered domain so no
domain appears in both training and test data. Random splits overstate performance
here because URLs from one domain are near-duplicates. The shipped model was trained
on train + validation only; the test set was never used for training or tuning.

**Overall**

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.9885 | [0.9877, 0.9894] |
| PR-AUC (average precision) | 0.960 | random baseline 0.151 |
| Best-F1 threshold | 0.84 (F1 0.900) | |

**Operating points**

| Threshold | Precision | Recall (TPR) | FPR | FNR | F1 | Accuracy | Balanced acc. | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 0.502 | 0.985 | 0.174 | 0.015 | 0.665 | 0.850 | 0.905 | 13228 / 13125 / 204 / 62375 |
| 0.30 | 0.671 | 0.965 | 0.084 | 0.035 | 0.791 | 0.923 | 0.940 | 12957 / 6367 / 475 / 69133 |
| 0.50 | 0.775 | 0.943 | 0.049 | 0.057 | 0.851 | 0.950 | 0.947 | 12671 / 3675 / 761 / 71825 |
| 0.70 | 0.868 | 0.911 | 0.025 | 0.089 | 0.889 | 0.966 | 0.943 | 12236 / 1863 / 1196 / 73637 |
| 0.80 | 0.909 | 0.888 | 0.016 | 0.112 | 0.899 | 0.970 | 0.936 | 11930 / 1189 / 1502 / 74311 |
| 0.90 | 0.957 | 0.843 | 0.007 | 0.157 | 0.897 | 0.971 | 0.918 | 11326 / 505 / 2106 / 74995 |
| 0.95 | 0.981 | 0.791 | 0.003 | 0.209 | 0.876 | 0.966 | 0.894 | 10624 / 211 / 2808 / 75289 |

At threshold 0.7, 95% bootstrap CIs are: precision [0.862, 0.873], recall
[0.906, 0.916], FPR [0.024, 0.026].

**Breakdown by URL characteristic (threshold 0.7)**

| Slice | n | Malicious rate | Precision | Recall | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Has query string | 9,912 | 22.7% | 0.964 | 0.952 | 0.010 | 0.996 |
| No query string | 79,020 | 14.2% | 0.850 | 0.903 | 0.026 | 0.987 |
| Has path | 88,528 | 14.7% | 0.865 | 0.913 | 0.025 | 0.989 |
| Length > 100 chars | 4,129 | 30.3% | 0.960 | 0.988 | 0.018 | 0.997 |
| Length ≤ 100 chars | 84,803 | 14.4% | 0.859 | 0.903 | 0.025 | 0.988 |
| Raw-IP host | 820 | 99.2% | 0.992 | 1.000 | n/a | 0.978 |

Raw-IP FPR is not meaningful: only 7 benign raw-IP URLs exist in the test set. The
model flags all of them.

**Known failure: popular legitimate sites.** `google.com` (0.917),
`https://www.google.com/search?q=weather` (1.000), `wikipedia.org`, `github.com`, and
`amazon.in` are all flagged PHISHING. The training data's benign URLs are mostly
obscure personal and small-business pages, so popular sites look out of distribution.
The test-set metrics above do not capture this: they measure performance on this
dataset's distribution, not on the URLs most users visit. Fixing it needs benign
examples from a top-sites list (e.g. Tranco) and a re-evaluation.

### Email classifier

The pipeline is written and smoke-tested on synthetic data only. Results on a
real labeled email dataset are not yet available (see Limitations).

## Project layout

```
features.py              URL feature extraction (shared by training and prediction)
train.py                 Grouped split, alpha selection, baseline comparison, model export
predict.py               Score URLs from the command line
email/train_email.py     Email text classifier (TF-IDF + logistic regression)
tests/test_features.py   Unit tests for feature extraction
metrics.json             Full test metrics from the last URL training run
urls.csv                 Training data: 420k labeled URLs (url, label)
phish_url_model.joblib   Trained URL model
requirements.txt         Pinned dependencies
```

## Setup

```
pip install -r requirements.txt
```

## Usage

Score URLs with the trained model:

```
python predict.py example.com "http://192.168.0.1/login/verify-account"
```

Output: `score  label  url`, where `label` is `PHISHING` if score ≥ 0.5 (change
with `--threshold`).

Retrain and evaluate the URL model (takes several minutes):

```
python train.py
```

Run tests:

```
pytest -q tests
```

Train the email model on any CSV with a text column and a label column:

```
python email/train_email.py --data emails.csv --text-col body --label-col label
```

## Method

- **URL features:** character 3–5-gram TF-IDF (up to 150k features) plus 21
  handcrafted features: length and component lengths, counts of `-`, `@`, `?`,
  `=`, `%`, raw-IP host, punycode, HTTPS, and suspicious keywords.
- **Model:** logistic regression trained with SGD and balanced class weights.
  The regularization strength is chosen on a validation split, not the test set.
- **Evaluation:** domain-grouped train/validation/test splits; threshold
  sweep at 0.5, 0.7, and 0.9.

## Limitations

- The URL model looks only at the URL string. It does not fetch pages, check
  DNS, or inspect redirects.
- The training data is an unverified public collection. Label quality is not
  audited, and the domain grouping is approximate (last two labels only, so
  `.co.uk`-style domains are grouped too coarsely).
- A false positive on a major site (see above) means the model should not be
  used as the only control for blocking URLs.
- The URL model's per-slice results rule out one hypothesis: query strings are not
  a source of false positives here (FPR 1.0% with a query string, 2.6% without).
- The email model has not been evaluated on a real dataset. The dataset
  download was blocked in the build environment.
