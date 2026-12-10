"""Handcrafted URL features. Shared by training and prediction so they never diverge."""
import re
from urllib.parse import urlparse

SUSPICIOUS_TERMS = ['login', 'verify', 'update', 'secure', 'account',
                    'bank', 'signin', 'confirm', 'paypal', 'ebay', 'password']

FEATURE_NAMES = [
    'length', 'host_length', 'path_length', 'query_length',
    'dot_count', 'hyphen_count', 'at_count', 'question_count', 'equals_count',
    'underscore_count', 'percent_count', 'double_slash_count',
    'host_digit_count', 'digit_ratio', 'raw_ip_host', 'is_https',
    'punycode', 'tld_len_2', 'tld_len_gt6', 'suspicious_term_count', 'path_depth',
]


def url_features(url):
    """Return a fixed-length list of numeric features for one URL string."""
    s = str(url)
    try:
        p = urlparse(s if '://' in s else 'http://' + s)
        host = p.hostname or ''
        path = p.path or ''
        query = p.query or ''
        scheme = p.scheme
    except ValueError:  # malformed URLs (e.g. broken IPv6 brackets) occur in the data
        parts = s.split('/')
        host, path, query, scheme = parts[0], '/'.join(parts[1:]), '', ''
    tld = host.rsplit('.', 1)[-1] if '.' in host else ''
    return [
        len(s), len(host), len(path), len(query),
        host.count('.'), s.count('-'), s.count('@'), s.count('?'), s.count('='),
        s.count('_'), s.count('%'), s.count('//'),
        sum(c.isdigit() for c in host), sum(c.isdigit() for c in s) / max(len(s), 1),
        int(bool(re.fullmatch(r'[\d.]+', host))),
        int(scheme == 'https'), int(host.startswith('xn--')),
        int(len(tld) == 2), int(len(tld) > 6),
        sum(term in s.lower() for term in SUSPICIOUS_TERMS),
        len(path.split('/')) - 1,
    ]


def registered_domain(url):
    """Approximate registered domain (last two labels) used to group URLs in splits."""
    s = str(url)
    try:
        host = urlparse(s if '://' in s else 'http://' + s).hostname or s
    except ValueError:
        host = s.split('/')[0]
    labels = host.lower().split('.')
    return '.'.join(labels[-2:]) if len(labels) >= 2 else host.lower()
