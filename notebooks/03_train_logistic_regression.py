
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load processed dataset
df = pd.read_csv("data/processed/cleaned_jobs.csv")

print("Dataset loaded:", df.shape)

# 2. Select input and target
X = df["combined_text"].fillna("")
y = df["fraudulent"]

# 3. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Build ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

# 5. Train model
print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)

print("Training completed!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Fraudulent"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fake_job_model.pkl")

print("\nModel saved at models/fake_job_model.pkl")

# 9. Test with a sample job posting
sample_job = """
Work from home. Earn thousands every week.
No experience required. Pay registration fee
to receive your job offer immediately.
"""

prediction = model.predict([sample_job])[0]
probability = model.predict_proba([sample_job])[0][1]

print("\n========== SAMPLE PREDICTION ==========")
print("Prediction:", "Fraudulent" if prediction == 1 else "Genuine")
print("Fraud probability:", round(probability * 100, 2), "%")
