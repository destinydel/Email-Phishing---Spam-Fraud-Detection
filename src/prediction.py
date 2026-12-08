
"""
Prediction utilities for the Email Phishing / Spam / Fraud Detection project.
"""

from __future__ import annotations

import html
import ipaddress
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack


# ---------------------------------------------------------
# Paths and feature definitions
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl",
    "t.co", "ow.ly", "is.gd", "buff.ly"
}

URL_PATTERN = re.compile(
    r"""(?:https?://|www\.)[^\s<>"'()\[\]{}]+""",
    re.IGNORECASE
)

EXPECTED_FEATURES = [
    "subject_length",
    "body_length",
    "total_length",
    "subject_word_count",
    "body_word_count",
    "total_word_count",
    "exclamation_count",
    "question_count",
    "digit_count",
    "dollar_count",
    "has_subject",
    "has_body",
    "has_dollar_sign",
    "exclamation_ratio",
    "digit_ratio",
    "avg_word_length",
    "url_count",
    "url_unique_domains",
    "url_max_length",
    "url_avg_length",
    "url_has_ip",
    "url_has_http_only",
    "url_has_at_symbol",
    "url_has_shortener",
    "url_max_subdomains",
    "url_has_query",
    "url_max_query_params",
    "url_max_path_depth",
    "url_has_fragment",
    "url_has_port",
    "url_has_punycode",
    "url_has_encoded_chars"
]


# ---------------------------------------------------------
# Load models
# ---------------------------------------------------------

def load_models():

    required_files = [
        "tfidf_vectorizer.pkl",
        "imputer.pkl",
        "engineered_features.pkl",
        "naive_bayes.pkl",
        "random_forest.pkl",
        "decision_tree.pkl",
        "logistic_regression.pkl"
    ]

    missing = [
        name for name in required_files
        if not (MODEL_DIR / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing model files in {MODEL_DIR}: {missing}"
        )

    loaded = {
        "tfidf": joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl"),
        "imputer": joblib.load(MODEL_DIR / "imputer.pkl"),
        "engineered_features": joblib.load(
            MODEL_DIR / "engineered_features.pkl"
        ),
        "naive_bayes": joblib.load(MODEL_DIR / "naive_bayes.pkl"),
        "random_forest": joblib.load(MODEL_DIR / "random_forest.pkl"),
        "decision_tree": joblib.load(MODEL_DIR / "decision_tree.pkl"),
        "logistic_regression": joblib.load(
            MODEL_DIR / "logistic_regression.pkl"
        )
    }

    # Load logistic regression model and scaler.
    logistic_bundle = loaded["logistic_regression"]

    if not isinstance(logistic_bundle, dict):
        raise TypeError(
            "logistic_regression.pkl must contain a model and scaler."
        )

    if "model" not in logistic_bundle or "scaler" not in logistic_bundle:
        raise ValueError(
            "Logistic regression bundle is missing model or scaler."
        )

    loaded["logistic_model"] = logistic_bundle["model"]
    loaded["logistic_scaler"] = logistic_bundle["scaler"]

    # Verify feature names and order.
    saved_features = list(loaded["engineered_features"])

    if saved_features != EXPECTED_FEATURES:
        raise ValueError(
            "Saved engineered features do not match prediction.py.\n"
            f"Saved: {saved_features}\n"
            f"Expected: {EXPECTED_FEATURES}"
        )

    return loaded


# ---------------------------------------------------------
# Clean email text
# ---------------------------------------------------------

def clean_email_text(value) -> str:

    if pd.isna(value):
        return ""

    text = str(value)

    # Decode HTML entities.
    while True:
        decoded = html.unescape(text)

        if decoded == text:
            break

        text = decoded

    # Preserve URLs and email addresses in angle brackets.
    text = re.sub(
        r"<((?:https?://|mailto:)[^<>\s]+)>",
        r" \1 ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"<([^<>\s]+@[^<>\s]+)>",
        r" \1 ",
        text
    )

    # Preserve URLs inside HTML anchor tags.
    text = re.sub(
        r"""<a\s[^>]*?href\s*=\s*["']?([^"'\s>]+)[^>]*>""",
        r" \1 ",
        text,
        flags=re.IGNORECASE
    )

    # Remove remaining HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize whitespace and lowercase.
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


# ---------------------------------------------------------
# URL extraction and parsing
# ---------------------------------------------------------

def extract_urls(subject: str, body: str) -> list[str]:

    found = URL_PATTERN.findall(subject + " " + body)

    cleaned = [
        url.rstrip(".,;:!?").lower()
        for url in found
    ]

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(cleaned))


def safe_urlparse(url: str):

    # Remove control characters that can cause parsing errors.
    url = "".join(
        char for char in str(url)
        if unicodedata.category(char)[0] != "C"
    ).strip()

    if not url:
        return urlparse("")

    if "://" not in url:
        url = "http://" + url

    try:
        return urlparse(url)
    except ValueError:
        return urlparse("")


def get_domain(url: str) -> str:

    try:
        return safe_urlparse(url).hostname or ""
    except ValueError:
        return ""


def is_ip(domain: str) -> bool:

    try:
        ipaddress.ip_address(domain)
        return True
    except ValueError:
        return False


def has_port(parsed_url) -> bool:

    try:
        return parsed_url.port is not None
    except ValueError:
        return False


# ---------------------------------------------------------
# URL feature extraction
# ---------------------------------------------------------

def extract_url_features(urls: list[str]) -> dict:

    parsed = [safe_urlparse(url) for url in urls]

    domains = [
        parsed_url.hostname or ""
        for parsed_url in parsed
    ]

    return {
        "url_count": len(urls),

        "url_unique_domains": len(
            set(domain for domain in domains if domain)
        ),

        "url_max_length": max(
            (len(url) for url in urls),
            default=0
        ),

        "url_avg_length": (
            sum(len(url) for url in urls) / len(urls)
            if urls else 0
        ),

        "url_has_ip": int(
            any(is_ip(domain) for domain in domains)
        ),

        "url_has_http_only": int(
            any(url.startswith("http://") for url in urls)
        ),

        "url_has_at_symbol": int(
            any("@" in url for url in urls)
        ),

        "url_has_shortener": int(
            any(
                domain.removeprefix("www.") in SHORTENERS
                for domain in domains
            )
        ),

        "url_max_subdomains": max(
            (domain.count(".") for domain in domains),
            default=0
        ),

        "url_has_query": int(
            any(parsed_url.query for parsed_url in parsed)
        ),

        "url_max_query_params": max(
            (
                parsed_url.query.count("&") + 1
                if parsed_url.query else 0
                for parsed_url in parsed
            ),
            default=0
        ),

        "url_max_path_depth": max(
            (
                len([
                    part for part in parsed_url.path.split("/")
                    if part
                ])
                for parsed_url in parsed
            ),
            default=0
        ),

        "url_has_fragment": int(
            any(parsed_url.fragment for parsed_url in parsed)
        ),

        "url_has_port": int(
            any(has_port(parsed_url) for parsed_url in parsed)
        ),

        "url_has_punycode": int(
            any("xn--" in domain for domain in domains)
        ),

        "url_has_encoded_chars": int(
            any("%" in url for url in urls)
        )
    }


# ---------------------------------------------------------
# Text feature extraction
# ---------------------------------------------------------

def count_words(text: str) -> int:

    return len(re.findall(r"\b\w+\b", str(text)))


def build_engineered_features(
    subject: str,
    body: str
) -> pd.DataFrame:

    subject = clean_email_text(subject)
    body = clean_email_text(body)

    combined_text = subject + " " + body

    subject_length = len(subject)
    body_length = len(body)
    total_length = subject_length + body_length

    subject_word_count = count_words(subject)
    body_word_count = count_words(body)
    total_word_count = subject_word_count + body_word_count

    exclamation_count = combined_text.count("!")
    question_count = combined_text.count("?")
    digit_count = len(re.findall(r"\d", combined_text))
    dollar_count = combined_text.count("$")

    words = re.findall(r"\b\w+\b", combined_text)

    avg_word_length = (
        sum(len(word) for word in words) / len(words)
        if words else 0
    )

    # Extract URLs and calculate all URL features.
    urls = extract_urls(subject, body)
    url_features = extract_url_features(urls)

    # Build all 32 features.
    row = {
        "subject_length": subject_length,
        "body_length": body_length,
        "total_length": total_length,

        "subject_word_count": subject_word_count,
        "body_word_count": body_word_count,
        "total_word_count": total_word_count,

        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "digit_count": digit_count,
        "dollar_count": dollar_count,

        "has_subject": int(bool(subject.strip())),
        "has_body": int(bool(body.strip())),
        "has_dollar_sign": int("$" in combined_text),

        "exclamation_ratio": (
            exclamation_count / total_length
            if total_length else 0
        ),

        "digit_ratio": (
            digit_count / total_length
            if total_length else 0
        ),

        "avg_word_length": avg_word_length,

        **url_features
    }

    # Verify that all expected features exist.
    missing = [
        name for name in EXPECTED_FEATURES
        if name not in row
    ]

    if missing:
        raise ValueError(
            f"Missing engineered features: {missing}"
        )

    # Return features in the exact training order.
    return pd.DataFrame(
        [[row[name] for name in EXPECTED_FEATURES]],
        columns=EXPECTED_FEATURES
    )


# ---------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------

def _phishing_probability(model, features):

    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        return 0.0

    return float(probabilities[classes.index(1)])


def _format_result(model, features):

    prediction = int(model.predict(features)[0])

    probability = _phishing_probability(
        model,
        features
    )

    return {
        "prediction": prediction,
        "label": (
            "Phishing / Spam"
            if prediction == 1
            else "Legitimate"
        ),
        "phishing_probability": probability
    }


# ---------------------------------------------------------
# Main prediction function
# ---------------------------------------------------------

def predict_email(
    subject: str = "",
    body: str = "",
    models: dict | None = None
) -> dict:

    if models is None:
        models = load_models()

    subject_clean = clean_email_text(subject)
    body_clean = clean_email_text(body)

    # TF-IDF features.
    combined_text = subject_clean + " " + body_clean

    tfidf_features = models["tfidf"].transform(
        [combined_text]
    )

    # Engineered numerical features.
    engineered_df = build_engineered_features(
        subject_clean,
        body_clean
    )

    engineered_values = engineered_df[
        models["engineered_features"]
    ]

    engineered_values = engineered_values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Apply the saved training imputer.
    engineered_imputed = models["imputer"].transform(
        engineered_values
    )

    # Random Forest and Decision Tree inputs.
    combined_features = hstack([
        tfidf_features,
        csr_matrix(engineered_imputed)
    ]).tocsr()

    # Logistic Regression input.
    engineered_log = np.log1p(engineered_imputed)

    engineered_scaled = models["logistic_scaler"].transform(
        engineered_log
    )

    logistic_features = hstack([
        tfidf_features,
        csr_matrix(engineered_scaled)
    ]).tocsr()

    # Generate predictions.
    results = {
        "Naive Bayes": _format_result(
            models["naive_bayes"],
            tfidf_features
        ),

        "Random Forest": _format_result(
            models["random_forest"],
            combined_features
        ),

        "Decision Tree": _format_result(
            models["decision_tree"],
            combined_features
        ),

        "Logistic Regression": _format_result(
            models["logistic_model"],
            logistic_features
        )
    }

    return results


# ---------------------------------------------------------
# Quick test
# ---------------------------------------------------------

if __name__ == "__main__":

    sample_subject = "Urgent: Verify your account"

    sample_body = (
        "Your account has been suspended. "
        "Click here to verify your password: "
        "http://secure-example-login.com"
    )

    predictions = predict_email(
        sample_subject,
        sample_body
    )

    for model_name, result in predictions.items():

        probability = result["phishing_probability"]

        probability_text = (
            f"{probability:.2%}"
            if probability is not None
            else "Unavailable"
        )

        print(
            f"{model_name}: {result['label']} "
            f"(phishing probability: {probability_text})"
        )
