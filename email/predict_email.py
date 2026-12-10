"""Score email text with the trained email model.

Usage:
  python predict_email.py "Your account is suspended, verify your password now"
  python predict_email.py --file message.txt
"""
import argparse
import warnings
import joblib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='?')
    ap.add_argument('--file')
    ap.add_argument('--model', default='phish_email_model.joblib')
    ap.add_argument('--threshold', type=float, default=0.5)
    args = ap.parse_args()
    text = open(args.file, encoding='utf-8').read() if args.file else args.text
    if not text:
        ap.error('give email text or --file')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = joblib.load(args.model)
        p = m['clf'].predict_proba(m['vec'].transform([text]))[0, 1]
    print(f'{p:.3f}  {"PHISHING" if p >= args.threshold else "ok"}')


if __name__ == '__main__':
    main()
