'''
run test: python -m src.app.test_prediction

copy subject: Urgent: Account Suspension Notice
copy body: Your account has been suspended. Click here to verify your information: http://example



'''


from src.prediction import predict_email

subject = input("Enter the email subject: (Optional)\n\n")

print("Enter the email body:\n")
body_lines = []

while True:
    try:
        line = input()
        if line == "":
            break
        body_lines.append(line)
    except EOFError:
        break

body = "\n".join(body_lines)

#validate input
if not body.strip():
    print("Error: Email body cannot be empty.")


else:
    results = predict_email(subject, body)

    for model_name, result in results.items():
            print(f"\n{model_name.replace('_', ' ').title()}:")
            print("Prediction:", result["label"])
            print(
                "Phishing Probability:",
                f'{result["phishing_probability"]:.2%}'
            )