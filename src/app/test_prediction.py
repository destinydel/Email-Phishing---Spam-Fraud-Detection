# run with python -m src.app.test_prediction

from src.prediction import predict_email

subject = "Urgent: Verify Your Account"
body = """
Your account has been suspended.
Click here to verify your password immediately:
http://suspicious-example.com/login
"""

results = predict_email(subject, body)

print("Naive Bayes:", results["naive_bayes"])
print("Random Forest:", results["random_forest"])