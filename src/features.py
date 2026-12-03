
import re
import pandas as pd


# Suspicious keywords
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
    "credit"
]


# Final engineered feature list
ENGINEERED_FEATURES = [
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
    "url_has_suspicious_word"
]


# Count words in email text
def count_words(text):
    return len(re.findall(r"\b\w+\b", str(text)))


# Count suspicious keywords
def count_suspicious_words(text):
    text = str(text).lower()

    count = 0

    for word in SUSPICIOUS_KEYWORDS:
        pattern = rf"\b{re.escape(word)}\b"
        count += len(re.findall(pattern, text))

    return count


# Generate numerical features
def create_features(data_df):

    data_df = data_df.copy()

    # Handle missing text
    data_df["subject"] = data_df["subject"].fillna("")
    data_df["body"] = data_df["body"].fillna("")

    # Email length
    data_df["subject_length"] = data_df["subject"].str.len()
    data_df["body_length"] = data_df["body"].str.len()

    data_df["total_length"] = (
        data_df["subject_length"] +
        data_df["body_length"]
    )

    # Word counts
    data_df["subject_word_count"] = (
        data_df["subject"].apply(count_words)
    )

    data_df["body_word_count"] = (
        data_df["body"].apply(count_words)
    )

    data_df["total_word_count"] = (
        data_df["subject_word_count"] +
        data_df["body_word_count"]
    )

    # Suspicious keyword counts
    combined_text = (
        data_df["subject"] + " " + data_df["body"]
    )

    data_df["suspicious_word_count"] = (
        combined_text.apply(count_suspicious_words)
    )

    # Symbol and numerical features
    data_df["exclamation_count"] = combined_text.str.count("!")
    data_df["question_count"] = combined_text.str.count(r"\?")
    data_df["digit_count"] = combined_text.str.count(r"\d")
    data_df["dollar_count"] = combined_text.str.count(r"\$")

    return data_df
