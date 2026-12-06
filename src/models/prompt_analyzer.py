import joblib
import numpy as np

vectorizer = joblib.load("artifacts/tfidf_vectorizer.joblib")
clf_domain = joblib.load("artifacts/domain_classifier.joblib")
clf_complexity = joblib.load("artifacts/complexity_classifier.joblib")
clf_reasoning = joblib.load("artifacts/reasoning_classifier.joblib")

CONFIDENCE_THRESHOLD = 0.5

def analyze_prompt(prompt: str) -> dict:
    X = vectorizer.transform([prompt])

    domain_pred = clf_domain.predict(X)[0]
    confidence = float(np.max(clf_domain.predict_proba(X)))

    complexity_pred = clf_complexity.predict(X)[0]
    reasoning_pred = clf_reasoning.predict(X)[0]

    if confidence < CONFIDENCE_THRESHOLD:
        complexity_pred = "medium"
        reasoning_pred = "medium"

    return {
        "domain": domain_pred,
        "complexity": complexity_pred,
        "reasoning_need": reasoning_pred,
        "confidence": round(confidence, 2)
    }

if __name__ == "__main__":
    tests = [
        "Debug this Python code that loops infinitely",
        "What is the capital of France?",
        "Prove that square root of 2 is irrational",
        "Write a poem about autumn",
        "Summarize this document in 3 points"
    ]
    for t in tests:
        print(t, "→", analyze_prompt(t))