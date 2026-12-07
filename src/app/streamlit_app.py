# run from the project folder with:
# python3 -m streamlit run src/app/streamlit_app.py
# control c to exit

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# find the project folder so Python can see the src/ folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import load_models, predict_email


st.set_page_config(page_title="Phishing Email Detector", page_icon="📧", layout="wide")

st.title("📧 Phishing Email Detector")
st.write(
    "Paste in an email and four machine learning models will predict whether "
    "it is **legitimate** or **phishing/spam**. Not every field is required."
)


# load the saved models once and reuse them (instead of reloading on every click)
@st.cache_resource
def get_models():
    return load_models()


try:
    models = get_models()
except (FileNotFoundError, ValueError, TypeError) as error:
    st.error(f"Could not load the models.\n\n{error}")
    st.stop()


# input on the left, results on the right
left, right = st.columns(2, gap="large")


# ---------------------------------------------------------------------
# Email input
# ---------------------------------------------------------------------

with left:
    with st.form("email_form"):
        subject = st.text_input("Subject (optional)", placeholder="Paste email subject here...")
        body = st.text_area("Body (optional)", height=350, placeholder="Paste email text here...")

        st.caption("Enter at least a subject or a body.")

        submitted = st.form_submit_button("Check email", type="primary")


# ---------------------------------------------------------------------
# Prediction and results
# ---------------------------------------------------------------------

with right:
    if not submitted:
        st.info("Results will show up here after you click **Check email**.")
        st.stop()

    if not subject.strip() and not body.strip():
        st.warning("Please enter at least a subject or a body.")
        st.stop()

    results = predict_email(subject, body, models=models)

    # build one row per model
    rows = []
    for model_name, result in results.items():
        phishing_prob = result["phishing_probability"]
        is_phishing = result["prediction"] == 1

        # confidence = how sure the model is about the answer it picked
        confidence = phishing_prob if is_phishing else 1 - phishing_prob

        rows.append({
            "Model": model_name,
            "Prediction": result["label"],
            "Confidence": confidence,
            "Phishing probability": phishing_prob,
        })

    results_df = pd.DataFrame(rows)

    # overall verdict: how many of the 4 models flagged it
    votes = int((results_df["Prediction"] == "Phishing / Spam").sum())
    total = len(results_df)
    avg_prob = results_df["Phishing probability"].mean()

    st.subheader("Overall result")

    if votes > total / 2:
        st.error(f"🚩 **Likely phishing/spam**: {votes} of {total} models flagged this email.")
    elif votes < total / 2:
        st.success(f"✅ **Likely legitimate**: {total - votes} of {total} models think this email is safe.")
    else:
        st.warning(f"⚠️ **Models disagree**: {votes} of {total} models flagged this email. Be careful.")

    st.metric("Average phishing probability", f"{avg_prob:.1%}")

    # one card per model
    st.subheader("Each model's prediction")

    columns = st.columns(2)
    for i, row in results_df.iterrows():
        with columns[i % 2]:
            with st.container(border=True):
                icon = "🚩" if row["Prediction"] == "Phishing / Spam" else "✅"
                st.markdown(f"**{row['Model']}**")
                st.markdown(f"{icon} {row['Prediction']}")
                st.markdown(f"Phishing probability: **{row['Phishing probability']:.1%}**")
                st.progress(
                    float(row["Confidence"]),
                    text=f"Confidence: {row['Confidence']:.1%}",
                )

    st.caption(
        "Confidence is how sure each model is about its own answer. "
        "Phishing probability is the model's estimated chance that the email is phishing/spam."
    )
