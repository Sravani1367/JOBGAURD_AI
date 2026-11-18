
import pandas as pd
import os

# Load original dataset
df = pd.read_csv("data/raw/fake_job_postings.csv")

print("Original shape:", df.shape)

# 1. Remove duplicate records
df = df.drop_duplicates()

# 2. Remove job_id because it is only an identifier
df = df.drop(columns=["job_id"])

# 3. Identify text columns
text_columns = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

# 4. Handle missing text values
for column in text_columns:
    df[column] = df[column].fillna("").astype(str).str.strip()

# 5. Create one combined text column
df["combined_text"] = df[text_columns].agg(" ".join, axis=1)

# 6. Ensure binary columns are integers
binary_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

for column in binary_columns:
    df[column] = df[column].fillna(0).astype(int)

# 7. Preserve target variable
df["fraudulent"] = df["fraudulent"].astype(int)

# 8. Save processed dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/cleaned_jobs.csv",
    index=False
)

# 9. Display results
print("\n========== PREPROCESSING RESULTS ==========")
print("Final shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["fraudulent"].value_counts())

print("\nCombined text example:")
print(df["combined_text"].iloc[0][:500])

print("\nProcessed dataset saved successfully!")
