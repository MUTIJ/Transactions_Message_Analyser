# classify_transaction.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Small in-code training set (add more examples to improve accuracy)
TRAINING = [
    ("Received ", 1),
    ("You have received ", 1),
    ("Deposit of ", 1),
    ("Payment of ", 0),
    ("Sent ", 0),
    ("Withdrawal ", 0),
    ("Transfer ", 0),
    ("Paid ", 0),
]

messages, labels = zip(*TRAINING)

# Vectorize + train
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(messages)
model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

# Save model & vectorizer so you don't need to retrain each run (optional)
joblib.dump({'vectorizer': vectorizer, 'model': model}, 'txn_model.joblib')

def classify_message(text: str) -> str:
    X_new = vectorizer.transform([text])
    pred = model.predict(X_new)[0]
    return "INFLOW" if pred == 1 else "OUTFLOW"

if __name__ == "__main__":
    print("Transaction classifier. Type a message and press Enter. Type 'quit' to exit.")
    while True:
        msg = input("Enter transaction message: ").strip()
        if msg.lower() in ("quit", "exit"):
            print("Goodbye.")
            break
        try:
            result = classify_message(msg)
            print(" Predicted:", result)
        except Exception as e:
            print("Error:", e)
