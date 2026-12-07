"""
Prediction utilities for the Email Phishing / Spam / Fraud Detection project.

Expected location:
    email/
      models/
      src/
        prediction.py

Run from the project root or import from another module:
    from src.prediction import predict_email
    results = predict_email(subject="...", body="...")
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack


# ---------------------------------------------------------------------
# Paths and feature definitions
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

SUSPICIOUS_KEYWORDS = [
    "verify",
    "account",
    "password",
    "login",
    "urgent",
    "suspended",
    "payment",
    "confirm",
    "security",
    "click",
    "bank",
    "update",
    "limited",
    "immediately",
    "credit",
]

# These are the URL indicators used in the preprocessing notebook.
URL_SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "account", "update",
    "secure", "bank", "confirm", "password", "paypal",
]
SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co",
    "ow.ly", "is.gd", "buff.ly",
}
IP_PATTERN = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
URL_PATTERN = re.compile(r"""(?:https?://|www\.)[^\s<>"'()\[\]{}]+""")

# Keep this order identical to 03_feature_engineering.ipynb.
EXPECTED_ENGINEERED_FEATURES = [
    "subject_length",
    "body_length",
    "total_length",
    "subject_word_count",
    "body_word_count",
    "total_word_count",
    "suspicious_word_count",
    "exclamation_count",
    "question_count",
    "digit_count",
    "dollar_count",
    "url_count",
    "url_unique_domains",
    "url_has_ip",
    "url_has_http_only",
    "url_has_at_symbol",
    "url_has_shortener",
    "url_has_suspicious_word",
]


# ---------------------------------------------------------------------
# Load saved preprocessing objects and models
# ---------------------------------------------------------------------

def load_models():
    """Load the fitted preprocessing objects and all four classifiers."""
    required_files = [
        "tfidf_vectorizer.pkl",
        "imputer.pkl",
        "engineered_features.pkl",
        "naive_bayes.pkl",
        "random_forest.pkl",
        "decision_tree.pkl",
        "logistic_regression.pkl",
    ]

    missing = [name for name in required_files if not (MODEL_DIR / name).is_file()]
    if missing:
        missing_text = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            f"Missing model file(s) in {MODEL_DIR}:\n{missing_text}\n"
            "Make sure the model notebooks have been run and saved their outputs."
        )

    loaded = {
        "tfidf": joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl"),
        "imputer": joblib.load(MODEL_DIR / "imputer.pkl"),
        "engineered_features": joblib.load(MODEL_DIR / "engineered_features.pkl"),
        "naive_bayes": joblib.load(MODEL_DIR / "naive_bayes.pkl"),
        "random_forest": joblib.load(MODEL_DIR / "random_forest.pkl"),
        "decision_tree": joblib.load(MODEL_DIR / "decision_tree.pkl"),
        "logistic_regression": joblib.load(MODEL_DIR / "logistic_regression.pkl"),
    }

    # The logistic-regression notebook saves a dictionary:
    # {"model": log_model, "scaler": scaler}
    logistic_bundle = loaded["logistic_regression"]
    if isinstance(logistic_bundle, dict):
        if "model" not in logistic_bundle or "scaler" not in logistic_bundle:
            raise ValueError(
                "logistic_regression.pkl must contain 'model' and 'scaler'."
            )
        loaded["logistic_model"] = logistic_bundle["model"]
        loaded["logistic_scaler"] = logistic_bundle["scaler"]
    else:
        raise TypeError(
            "Expected logistic_regression.pkl to be a dictionary containing "
            "'model' and 'scaler', as saved by the Logistic Regression notebook."
        )

    saved_features = list(loaded["engineered_features"])
    if saved_features != EXPECTED_ENGINEERED_FEATURES:
        raise ValueError(
            "The saved engineered feature names/order do not match the "
            "feature engineering notebook.\n"
            f"Saved: {saved_features}\n"
            f"Expected: {EXPECTED_ENGINEERED_FEATURES}"
        )

    return loaded


# ---------------------------------------------------------------------
# Text cleaning - mirrors the preprocessing notebook
# ---------------------------------------------------------------------

def clean_email_text(value) -> str:
    """Decode HTML entities, preserve useful links, remove HTML tags."""
    if pd.isna(value):
        return ""

    text = str(value)

    # Decode nested HTML entities, as in the preprocessing notebook.
    while True:
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded

    # Preserve URLs and email addresses enclosed in angle brackets.
    text = re.sub(
        r"<((?:https?://|mailto:)[^<>\s]+)>",
        r" \1 ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<([^<>\s]+@[^<>\s]+)>", r" \1 ", text)

    # Preserve the URL from anchor href attributes before removing tags.
    text = re.sub(
        r"""<a\s[^>]*?href\s*=\s*["']?([^"'\s>]+)[^>]*>""",
        r" \1 ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    # The preprocessing notebook lowercases and strips subject/body.
    return text.strip().lower()


# ---------------------------------------------------------------------
# Feature extraction - mirrors 02_preprocess and 03_feature_engineering
# ---------------------------------------------------------------------

def extract_urls(subject: str, body: str) -> list[str]:
    """Extract URLs from the cleaned subject and body."""
    found = URL_PATTERN.findall(subject + " " + body)
    cleaned = [url.rstrip(".,;:!?").lower() for url in found]
    return list(dict.fromkeys(cleaned))


def get_domain(url: str) -> str:
    if url.startswith("www."):
        url = "http://" + url

    try:
        return urlparse(url).hostname or ""
    except ValueError:
        return ""


def extract_url_features(urls: list[str]) -> dict:
    domains = [get_domain(url) for url in urls]

    return {
        "url_count": len(urls),
        "url_unique_domains": len({domain for domain in domains if domain}),
        "url_has_ip": int(any(IP_PATTERN.match(domain) for domain in domains)),
        "url_has_http_only": int(any(url.startswith("http://") for url in urls)),
        "url_has_at_symbol": int(any("@" in url for url in urls)),
        "url_has_shortener": int(
            any(domain.removeprefix("www.") in SHORTENERS for domain in domains)
        ),
        "url_has_suspicious_word": int(
            any(word in url for url in urls for word in URL_SUSPICIOUS_WORDS)
        ),
    }


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", str(text)))


def count_suspicious_words(text: str) -> int:
    text = str(text).lower()
    count = 0

    for word in SUSPICIOUS_KEYWORDS:
        pattern = rf"\b{re.escape(word)}\b"
        count += len(re.findall(pattern, text))

    return count


def build_engineered_features(subject: str, body: str) -> pd.DataFrame:
    """
    Build the 18 numerical features in the exact training order.

    The two URL features url_max_length and url_max_subdomains are
    intentionally not included because they are not in the model's
    engineered_features list.
    """
    subject = clean_email_text(subject)
    body = clean_email_text(body)
    combined_text = subject + " " + body

    urls = extract_urls(subject, body)
    url_features = extract_url_features(urls)

    row = {
        "subject_length": len(subject),
        "body_length": len(body),
        "total_length": len(subject) + len(body),
        "subject_word_count": count_words(subject),
        "body_word_count": count_words(body),
        "total_word_count": count_words(subject) + count_words(body),
        "suspicious_word_count": count_suspicious_words(combined_text),
        "exclamation_count": combined_text.count("!"),
        "question_count": combined_text.count("?"),
        "digit_count": len(re.findall(r"\d", combined_text)),
        "dollar_count": combined_text.count("$"),
        **url_features,
    }

    # Enforce the same column names and order used during training.
    return pd.DataFrame(
        [[row[name] for name in EXPECTED_ENGINEERED_FEATURES]],
        columns=EXPECTED_ENGINEERED_FEATURES,
    )


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

def _phishing_probability(model, features) -> float | None:
    """Return probability for class 1, if the model supports predict_proba."""
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        return 0.0

    return float(probabilities[classes.index(1)])


def _format_result(model, features) -> dict:
    prediction = int(model.predict(features)[0])
    probability = _phishing_probability(model, features)

    return {
        "prediction": prediction,
        "label": "Phishing / Spam" if prediction == 1 else "Legitimate",
        "phishing_probability": probability,
    }


def predict_email(subject: str = "", body: str = "", models: dict | None = None) -> dict:
    """
    Predict whether an email is legitimate or phishing/spam.

    Returns predictions from Naive Bayes, Random Forest, Decision Tree,
    and Logistic Regression.
    """
    if models is None:
        models = load_models()

    subject_clean = clean_email_text(subject)
    body_clean = clean_email_text(body)

    # TF-IDF input: same subject + space + body text used in training.
    combined_text = subject_clean + " " + body_clean
    tfidf_features = models["tfidf"].transform([combined_text])

    # Numerical features: apply the saved median imputer learned on training data.
    engineered_df = build_engineered_features(subject_clean, body_clean)
    engineered_values = engineered_df[models["engineered_features"]]
    engineered_values = engineered_values.replace([np.inf, -np.inf], np.nan)
    engineered_imputed = models["imputer"].transform(engineered_values)

    # Combined input used by Random Forest and Decision Tree.
    combined_features = hstack(
        [tfidf_features, csr_matrix(engineered_imputed)]
    ).tocsr()

    # Logistic Regression training pipeline:
    # engineered features -> log1p -> fitted MaxAbsScaler -> hstack with TF-IDF.
    engineered_log = np.log1p(engineered_imputed)
    engineered_scaled = models["logistic_scaler"].transform(engineered_log)
    logistic_features = hstack(
        [tfidf_features, csr_matrix(engineered_scaled)]
    ).tocsr()

    results = {
        "Naive Bayes": _format_result(
            models["naive_bayes"], tfidf_features
        ),
        "Random Forest": _format_result(
            models["random_forest"], combined_features
        ),
        "Decision Tree": _format_result(
            models["decision_tree"], combined_features
        ),
        "Logistic Regression": _format_result(
            models["logistic_model"], logistic_features
        ),
    }

    return results


if __name__ == "__main__":
    # Quick test. Replace the sample email with one of your own.
    sample_subject = "Urgent: Verify your account"
    sample_body = (
        "Your account has been suspended. Click here to verify your password: "
        "http://secure-example-login.com"
    )

    predictions = predict_email(sample_subject, sample_body)

    for model_name, result in predictions.items():
        probability = result["phishing_probability"]
        probability_text = (
            f"{probability:.2%}" if probability is not None else "Unavailable"
        )
        print(
            f"{model_name}: {result['label']} "
            f"(phishing probability: {probability_text})"
        )
