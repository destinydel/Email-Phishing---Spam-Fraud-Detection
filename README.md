# Email Phish Project

A machine learning project that classifies emails as legitimate or potentially malicious using email content, metadata, and URL characteristics.

## Web Application

This project includes a Streamlit web application where users can submit email content and recieve a classification prediction.

### [Launch Web Application](https://email-phishing---spam-fraud-detection-wntgnyjnqkussgyqhxs22x.streamlit.app)

### Web App Pipeline
1. User submits an email subject and body
2. Email content is preprocessed
3. Features are extracted and transformed
4. Our four analyzed machine learning models separately make predictions
5. Classification results for each model is display (legitimate or phishing/spam)

## Machine Learning Workflow

The project uses seven Jupyter notebooks:

01_EDA.ipynb - Explores datasets, distributions, missing values, and duplicates

02_preprocess.ipynb - Cleans email data, removes HTML, normalizes text, and extracts URL features

03_feature_engineering.ipynb - Prepares email data for machine learning with engineering preprocessed features and implementing TF-IDF

04_logistic.ipynb - Logistic Regression Classifier

05_decision_tree.ipynb - Decision Tree classifier

06_random_forest.ipynb - Random Forest classifier

07_naive_bayes.ipynb - Naive Bayes classifier

Models are evaluated using accuracy, precision, F1-score, and confusion matrices.

## Dataset

The project combines 11 email datasets from Zenodo, with 203,176 email instances.

- 0 - Legitimate
- 1 - Phishing/Spam

[Link to Phishing Email Curated Dataset](https://zenodo.org/records/8339691)

Citation:
1. A. I. Champa, M. F. Rabbi, and M. F. Zibran, “Why phishing emails escape detection: A closer look at the failure points,” in 12th Interna- tional Symposium on Digital Forensics and Security (ISDFS), 2024, pp. 1–6.
2. A. I. Champa, M. F. Rabbi, and M. F. Zibran, “Curated datasets and feature analysis for phishing email detection with machine learning,” in 3rd IEEE International Conference on Computing and Machine Intelligence (ICMI), 2024, pp. 1–7.

## Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- Matoplotlib
- Jupyter Notebook
- Streamlit
- Git/GitHub
