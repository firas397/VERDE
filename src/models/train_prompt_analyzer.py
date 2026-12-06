import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

df = pd.read_csv("data/processed/prompts_final.csv")

train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df['domain'], random_state=42
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, lowercase=True)
X_train = vectorizer.fit_transform(train_df['prompt'])
X_test = vectorizer.transform(test_df['prompt'])

def train_and_compare(y_train, y_test, task_name):
    print(f"\n{'='*50}\n{task_name}\n{'='*50}")

    clf_lr = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf_lr.fit(X_train, y_train)
    pred_lr = clf_lr.predict(X_test)
    f1_lr = f1_score(y_test, pred_lr, average='macro')
    print("Logistic Regression macro-F1:", round(f1_lr, 3))

    clf_svm_base = LinearSVC(class_weight='balanced', max_iter=5000)
    clf_svm = CalibratedClassifierCV(clf_svm_base)
    clf_svm.fit(X_train, y_train)
    pred_svm = clf_svm.predict(X_test)
    f1_svm = f1_score(y_test, pred_svm, average='macro')
    print("Linear SVM macro-F1:", round(f1_svm, 3))

    best_model = clf_lr if f1_lr >= f1_svm else clf_svm
    best_pred = pred_lr if f1_lr >= f1_svm else pred_svm
    best_name = "LogisticRegression" if f1_lr >= f1_svm else "CalibratedLinearSVC"

    print(f"→ Modèle retenu: {best_name}")
    print(classification_report(y_test, best_pred, zero_division=0))
    return best_model

clf_domain = train_and_compare(train_df['domain'], test_df['domain'], "DOMAIN")
clf_complexity = train_and_compare(train_df['complexity'], test_df['complexity'], "COMPLEXITY")
clf_reasoning = train_and_compare(train_df['reasoning_need'], test_df['reasoning_need'], "REASONING_NEED")

joblib.dump(vectorizer, "artifacts/tfidf_vectorizer.joblib")
joblib.dump(clf_domain, "artifacts/domain_classifier.joblib")
joblib.dump(clf_complexity, "artifacts/complexity_classifier.joblib")
joblib.dump(clf_reasoning, "artifacts/reasoning_classifier.joblib")

print("\nTous les modèles sauvegardés dans artifacts/")