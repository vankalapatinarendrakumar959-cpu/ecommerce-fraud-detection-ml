"""
Classical Machine Learning Phishing Link (URL) Detector
Trains classical ML models (Logistic Regression, Random Forest, HistGradientBoosting)
on real labelled URLs (phishing_site_urls.csv) using lexical URL signals + TF-IDF
character n-grams (purely classical ML, no deep learning or external blacklist APIs).
"""

import math
import os
import re
import urllib.parse
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "verify", "secure", "account", "update", "confirm",
    "banking", "paypal", "amazon", "ebay", "apple", "microsoft", "wallet",
    "support", "webscr", "cmd", "redirect", "password", "otp", "kyc", "free",
)

RISKY_TLDS = (".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".pw", ".click", ".info")


def _shannon_entropy(text):
    if not text:
        return 0.0
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def normalize_url(url):
    u = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u_parsed = "http://" + u
    else:
        u_parsed = u
    return u, u_parsed


def extract_lexical_features(urls):
    """Extracts 16 numeric lexical security features from raw URL strings."""
    rows = []
    for raw in urls:
        orig, with_scheme = normalize_url(raw)
        lower = orig.lower()
        try:
            parsed = urllib.parse.urlparse(with_scheme)
            host = (parsed.netloc or "").split(":")[0].lower()
            path_q = (parsed.path or "") + ("?" + parsed.query if parsed.query else "")
        except ValueError:
            no_scheme = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", with_scheme)
            parts = no_scheme.split("/", 1)
            host = parts[0].split(":")[0].lower()
            path_q = "/" + parts[1] if len(parts) > 1 else ""

        has_https = 1.0 if lower.startswith("https://") else 0.0
        has_ip = 1.0 if re.search(r"(?:\d{1,3}\.){3}\d{1,3}", host) else 0.0
        url_len = float(len(orig))
        host_len = float(len(host))
        path_len = float(len(path_q))
        num_dots = float(orig.count("."))
        num_hyphens = float(orig.count("-"))
        num_at = float(orig.count("@"))
        num_slashes = float(orig.count("/"))
        num_qm = float(orig.count("?"))
        num_eq = float(orig.count("="))
        num_digits = float(sum(c.isdigit() for c in orig))
        digit_ratio = num_digits / url_len if url_len > 0 else 0.0
        subdomains = float(max(0, host.count(".") - 1)) if host else 0.0
        kw_hits = float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower))
        risky_tld = 1.0 if any(host.endswith(tld) for tld in RISKY_TLDS) else 0.0
        entropy = _shannon_entropy(orig)

        rows.append([
            url_len, host_len, path_len, has_https, has_ip,
            num_dots, num_hyphens, num_at, num_slashes, num_qm,
            num_eq, digit_ratio, subdomains, kw_hits, risky_tld, entropy,
        ])
    return np.asarray(rows, dtype=np.float64)


LEXICAL_FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "has_https", "has_ip_address",
    "num_dots", "num_hyphens", "num_at_symbol", "num_slashes", "num_query_marks",
    "num_equals", "digit_ratio", "subdomain_count", "suspicious_keyword_hits",
    "risky_tld", "url_entropy",
]


def _explain_url_signals(url):
    feats = extract_lexical_features([url])[0]
    reasons = []
    if feats[4] > 0:
        reasons.append("Uses raw IP address instead of domain name")
    if feats[7] > 0:
        reasons.append("Contains '@' symbol (URL credential obfuscation)")
    if feats[13] >= 1:
        reasons.append(f"Contains {int(feats[13])} high-risk phishing keyword(s) (e.g. login/verify/paypal/bank)")
    if feats[14] > 0:
        reasons.append("Uses high-risk top-level domain (.tk/.xyz/.top/etc.)")
    if feats[12] >= 3:
        reasons.append(f"Excessive subdomain depth ({int(feats[12])} subdomains)")
    if feats[0] > 75:
        reasons.append(f"Unusually long URL ({int(feats[0])} characters)")
    if feats[6] >= 3:
        reasons.append(f"Multiple hyphens ({int(feats[6])}) often used in brand-spoofing domains")
    if feats[3] == 0 and str(url).lower().startswith("http://"):
        reasons.append("Unencrypted HTTP protocol (no HTTPS)")
    if not reasons:
        reasons.append("No high-risk lexical anomalies detected")
    return reasons


def train_phishing_detector(csv_path=None, max_samples=80000, random_state=42):
    """
    Trains classical ML phishing URL classifiers on phishing_site_urls.csv
    and saves the best model selected by validation PR-AUC.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if csv_path is None:
        csv_path = os.path.join(base_dir, "data", "phishing_site_urls.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Phishing dataset not found at {csv_path}")

    print(f"[PhishingML] Loading URL dataset from: {csv_path}")
    df = pd.read_csv(csv_path).dropna(subset=["URL", "Label"]).drop_duplicates(subset=["URL"])

    # Normalize label: 'bad'/'phishing'/1 -> 1, 'good'/'legitimate'/0 -> 0
    label_str = df["Label"].astype(str).str.strip().str.lower()
    df["y"] = label_str.isin(["bad", "phishing", "1", "malicious"]).astype(int)

    if max_samples and len(df) > max_samples:
        df, _ = train_test_split(df, train_size=max_samples, stratify=df["y"], random_state=random_state)
        df = df.reset_index(drop=True)

    X_urls = np.asarray(df["URL"].astype(str).tolist(), dtype=object)
    y = np.asarray(df["y"].tolist(), dtype=int)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_urls, y, test_size=0.20, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=random_state
    )

    print(f"[PhishingML] Split: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,} (Phishing rate={y.mean()*100:.2f}%)")

    # Feature extraction strictly fit on Train (strip scheme for TF-IDF to match inference, keep raw for lexical)
    strip_scheme = lambda arr: [re.sub(r"^https?://", "", u, flags=re.IGNORECASE) for u in arr]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)
    X_tr_tfidf = vectorizer.fit_transform(strip_scheme(X_train))
    X_va_tfidf = vectorizer.transform(strip_scheme(X_val))
    X_te_tfidf = vectorizer.transform(strip_scheme(X_test))

    X_tr_lex = csr_matrix(extract_lexical_features(X_train))
    X_va_lex = csr_matrix(extract_lexical_features(X_val))
    X_te_lex = csr_matrix(extract_lexical_features(X_test))

    X_tr_full = hstack([X_tr_tfidf, X_tr_lex]).tocsr()
    X_va_full = hstack([X_va_tfidf, X_va_lex]).tocsr()
    X_te_full = hstack([X_te_tfidf, X_te_lex]).tocsr()

    # Classical ML models: Logistic Regression (sparse TF-IDF + lexical) vs Random Forest & HistGradientBoosting (lexical)
    candidates = {
        "Logistic Regression (TF-IDF + Lexical)": (
            LogisticRegression(class_weight="balanced", max_iter=1000, C=2.0, random_state=random_state),
            X_tr_full, X_va_full, X_te_full, True
        ),
        "Random Forest (Lexical)": (
            RandomForestClassifier(n_estimators=120, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=random_state),
            X_tr_lex.toarray(), X_va_lex.toarray(), X_te_lex.toarray(), False
        ),
        "HistGradientBoosting (Lexical)": (
            HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, class_weight="balanced", random_state=random_state),
            X_tr_lex.toarray(), X_va_lex.toarray(), X_te_lex.toarray(), False
        ),
    }

    val_scores = {}
    test_metrics = {}
    trained = {}

    for name, (clf, x_tr, x_va, x_te, uses_tfidf) in candidates.items():
        print(f"[PhishingML] Training {name}...")
        clf.fit(x_tr, y_train)
        trained[name] = (clf, uses_tfidf)

        va_prob = clf.predict_proba(x_va)[:, 1]
        val_scores[name] = average_precision_score(y_val, va_prob)

        te_prob = clf.predict_proba(x_te)[:, 1]
        te_pred = (te_prob >= 0.50).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, te_pred, labels=[0, 1]).ravel()
        test_metrics[name] = {
            "Recall": float(recall_score(y_test, te_pred, zero_division=0)),
            "Precision": float(precision_score(y_test, te_pred, zero_division=0)),
            "F1-Score": float(f1_score(y_test, te_pred, zero_division=0)),
            "PR-AUC": float(average_precision_score(y_test, te_prob)),
            "ROC-AUC": float(roc_auc_score(y_test, te_prob)),
            "FPR": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        }
        print(f"  -> Test PR-AUC: {test_metrics[name]['PR-AUC']:.4f} | Recall: {test_metrics[name]['Recall']*100:.2f}% | Precision: {test_metrics[name]['Precision']*100:.2f}%")

    best_name = max(val_scores.keys(), key=lambda k: val_scores[k])
    best_clf, uses_tfidf = trained[best_name]

    # Tune threshold on validation to minimize false alarms (FPR <= 2.5%) while maximizing recall
    best_x_va = X_va_full if uses_tfidf else X_va_lex.toarray()
    va_prob_best = best_clf.predict_proba(best_x_va)[:, 1]
    best_thresh = 0.50
    best_rec = -1.0
    for t in np.linspace(0.10, 0.95, 86):
        pred = (va_prob_best >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= 0.025 and rec > best_rec:
            best_rec = rec
            best_thresh = float(t)

    package = {
        "model": best_clf,
        "model_name": best_name,
        "uses_tfidf": uses_tfidf,
        "vectorizer": vectorizer if uses_tfidf else None,
        "optimal_threshold": round(best_thresh, 4),
        "test_metrics": test_metrics,
        "total_urls_used": int(len(df)),
    }

    models_dir = os.path.join(base_dir, "models_saved")
    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    out_model = os.path.join(models_dir, "phishing_url_detector.joblib")
    joblib.dump(package, out_model)
    pd.DataFrame(test_metrics).T.to_csv(os.path.join(reports_dir, "phishing_url_evaluation.csv"))
    print(f"[PhishingML] Champion saved: {out_model} ({best_name}, threshold={best_thresh:.2f})")
    return package


def load_phishing_detector():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models_saved", "phishing_url_detector.joblib")
    if not os.path.exists(model_path):
        return train_phishing_detector()
    return joblib.load(model_path)


def predict_url(url, package=None):
    """Predicts whether a URL is LEGITIMATE or PHISHING LINK using classical ML."""
    if package is None:
        package = load_phishing_detector()

    raw = str(url).strip()
    # Dataset URLs in phishing_site_urls.csv mostly omit http:// / https://; score clean normalized string too
    lex = extract_lexical_features([raw])
    if package["uses_tfidf"]:
        cleaned_for_tfidf = re.sub(r"^https?://", "", raw, flags=re.IGNORECASE)
        tfidf = package["vectorizer"].transform([cleaned_for_tfidf])
        X_in = hstack([tfidf, csr_matrix(lex)]).tocsr()
    else:
        X_in = lex

    prob = float(package["model"].predict_proba(X_in)[0, 1])
    thresh = float(package["optimal_threshold"])
    is_phish = int(prob >= thresh)

    return {
        "url": raw,
        "phishing_probability": prob,
        "threshold": thresh,
        "is_phishing": is_phish,
        "classification": "PHISHING / SUSPICIOUS LINK" if is_phish else "LEGITIMATE LINK",
        "risk_signals": _explain_url_signals(raw),
        "model_name": package["model_name"],
    }
