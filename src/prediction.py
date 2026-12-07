
import re
import html
import joblib
import pandas as pd

from pathlib import Path
from urllib.parse import urlparse
from scipy.sparse import hstack, csr_matrix


# --------------------------------------------------
# Load saved models and preprocessing objects
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
imputer = joblib.load(MODEL_DIR / "imputer.pkl")
engineered_features = joblib.load(MODEL_DIR / "engineered_features.pkl")

naive_bayes = joblib.load(MODEL_DIR / "naive_bayes.pkl")
random_forest = joblib.load(MODEL_DIR / "random_forest.pkl")


# --------------------------------------------------
# Text cleaning (same approach as preprocessing)
# --------------------------------------------------

def clean_email_text(text):
    if pd.isna(text):
        return ""

    text = str(text)

    while True:
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded

    text = re.sub(
        r"<((?:https?://|mailto:)[^<>\s]+)>",
        r" \1 ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"<([^<>\s]+@[^<>\s]+)>", r" \1 ", text)

    text = re.sub(
        r"<a\s[^>]*?href\s*=\s*[\"']?([^\"'\s>]+)[^>]*>",
        r" \1 ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


# --------------------------------------------------
# URL extraction and URL features
# --------------------------------------------------

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+"
)

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "account", "update",
    "secure", "bank", "confirm", "password", "paypal"
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co",
    "ow.ly", "is.gd", "buff.ly"
}

IP_PATTERN = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def find_urls(subject, body):
    found = URL_PATTERN.findall(subject + " " + body)

    cleaned = [
        url.rstrip(".,;:!?").lower()
        for url in found
    ]

    return list(dict.fromkeys(cleaned))


def get_domain(url):
    if url.startswith("www."):
        url = "http://" + url

    try:
        return urlparse(url).hostname or ""
    except ValueError:
        return ""


def url_features(urls):
    domains = [get_domain(url) for url in urls]

    return {
        "url_count": len(urls),
        "url_unique_domains": len({d for d in domains if d}),
        "url_max_length": max((len(u) for u in urls), default=0),
        "url_has_ip": int(any(IP_PATTERN.match(d) for d in domains)),
        "url_has_http_only": int(any(u.startswith("http://") for u in urls)),
        "url_has_at_symbol": int(any("@" in u for u in urls)),
        "url_has_shortener": int(
            any(d.removeprefix("www.") in SHORTENERS for d in domains)
        ),
        "url_has_suspicious_word": int(
            any(word in url for url in urls for word in SUSPICIOUS_WORDS)
        ),
        "url_max_subdomains": max((d.count(".") for d in domains), default=0)
    }


# --------------------------------------------------
# Numerical feature extraction
# --------------------------------------------------

SUSPICIOUS_KEYWORDS = [
    "verify", "account", "password", "login", "urgent",
    "suspended", "payment", "confirm", "security",
    "click", "bank", "update", "limited",
    "immediately", "credit"
]


def count_words(text):
    return len(re.findall(r"\b\w+\b", str(text)))


def count_suspicious_words(text):
    text = str(text).lower()
    count = 0

    for word in SUSPICIOUS_KEYWORDS:
        pattern = rf"\b{re.escape(word)}\b"
        count += len(re.findall(pattern, text))

    return count


def extract_features(subject, body):
    subject = clean_email_text(subject)
    body = clean_email_text(body)

    combined_text = subject + " " + body

    urls = find_urls(subject, body)
    url_data = url_features(urls)

    subject_word_count = count_words(subject)
    body_word_count = count_words(body)

    features = {
        "subject_length": len(subject),
        "body_length": len(body),
        "total_length": len(subject) + len(body),

        "subject_word_count": subject_word_count,
        "body_word_count": body_word_count,
        "total_word_count": subject_word_count + body_word_count,

        "suspicious_word_count": count_suspicious_words(combined_text),

        "exclamation_count": combined_text.count("!"),
        "question_count": combined_text.count("?"),
        "digit_count": len(re.findall(r"\d", combined_text)),
        "dollar_count": combined_text.count("$"),

        "url_count": url_data["url_count"],
        "url_unique_domains": url_data["url_unique_domains"],
        "url_has_ip": url_data["url_has_ip"],
        "url_has_http_only": url_data["url_has_http_only"],
        "url_has_at_symbol": url_data["url_has_at_symbol"],
        "url_has_shortener": url_data["url_has_shortener"],
        "url_has_suspicious_word": url_data["url_has_suspicious_word"]
    }

    # Keep the exact feature order used during training
    return pd.DataFrame(
        [[features[name] for name in engineered_features]],
        columns=engineered_features
    ), combined_text


# --------------------------------------------------
# Predict using both models
# --------------------------------------------------

def predict_email(subject, body):

    # Extract features
    structured_features, combined_text = extract_features(
        subject, body
    )

    # Convert text to TF-IDF
    text_features = tfidf.transform([combined_text])

    # Naive Bayes uses TF-IDF only
    nb_prediction = naive_bayes.predict(text_features)[0]
    nb_probabilities = naive_bayes.predict_proba(text_features)[0]

    # Random Forest uses TF-IDF + numerical features
    structured_features = structured_features.replace(
        [float("inf"), float("-inf")], float("nan")
    )

    structured_features = imputer.transform(structured_features)

    combined_features = hstack([
        text_features,
        csr_matrix(structured_features)
    ]).tocsr()

    rf_prediction = random_forest.predict(combined_features)[0]
    rf_probabilities = random_forest.predict_proba(combined_features)[0]

    # Find the probability corresponding to class 1
    nb_phishing_index = list(naive_bayes.classes_).index(1)
    rf_phishing_index = list(random_forest.classes_).index(1)

    return {
        "naive_bayes": {
            "prediction": int(nb_prediction),
            "label": "Phishing / Spam" if nb_prediction == 1 else "Legitimate",
            "phishing_probability": float(nb_probabilities[nb_phishing_index])
        },

        "random_forest": {
            "prediction": int(rf_prediction),
            "label": "Phishing / Spam" if rf_prediction == 1 else "Legitimate",
            "phishing_probability": float(rf_probabilities[rf_phishing_index])
        }
    }
