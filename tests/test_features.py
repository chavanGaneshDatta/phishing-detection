import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from features import url_features, registered_domain, FEATURE_NAMES


def test_length_and_count_of_features():
    assert len(url_features('example.com')) == len(FEATURE_NAMES)


def test_raw_ip_host_is_flagged():
    idx = FEATURE_NAMES.index('raw_ip_host')
    assert url_features('http://192.168.0.1/login')[idx] == 1
    assert url_features('https://example.com')[idx] == 0


def test_suspicious_terms_counted():
    idx = FEATURE_NAMES.index('suspicious_term_count')
    assert url_features('http://x.com/login/verify-account')[idx] >= 2


def test_https_flag():
    idx = FEATURE_NAMES.index('is_https')
    assert url_features('https://example.com')[idx] == 1
    assert url_features('example.com')[idx] == 0


def test_malformed_url_does_not_crash():
    url_features('http://[broken/path')  # malformed IPv6 bracket seen in the dataset


def test_registered_domain_groups_subdomains():
    assert registered_domain('http://login.paypal.com/x') == 'paypal.com'
    assert registered_domain('example.com') == 'example.com'
