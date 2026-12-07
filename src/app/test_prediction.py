from src.prediction import predict_email

subject = "Urgent: Verify Your Account"

body = """
Your account has been suspended.
Click here to verify your information:
http://example.com/login
"""

results = predict_email(subject, body)

for model_name, result in results.items():

    print(f"\n{model_name.replace('_', ' ').title()}:")

    print("Prediction:", result["label"])

    print(
        "Phishing Probability:",
        f"{result['phishing_probability']:.2%}"
    )