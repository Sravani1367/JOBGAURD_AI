
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("data/processed/cleaned_jobs.csv")

X = df["combined_text"].fillna("")
y = df["fraudulent"]

# 2. Split dataset (same split as Logistic Regression)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Create Random Forest pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2
        )
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=150,
            max_depth=40,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
])

# 4. Train model
print("Training Random Forest...")

model.fit(X_train, y_train)

print("Training completed!")

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
print("\n========== RANDOM FOREST RESULTS ==========")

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

# 7. Save model separately
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("\nRandom Forest saved successfully!")

# 8. Test sample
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
