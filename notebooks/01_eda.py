
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/raw/fake_job_postings.csv")

# 1. Dataset dimensions
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 2. Column names
print("\n========== COLUMNS ==========")
print(df.columns.tolist())

# 3. First five records
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# 4. Dataset information
print("\n========== DATASET INFO ==========")
df.info()

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Duplicate records
print("\n========== DUPLICATES ==========")
print(df.duplicated().sum())

# 7. Target distribution
print("\n========== FRAUD DISTRIBUTION ==========")
print(df["fraudulent"].value_counts())

print("\n========== FRAUD PERCENTAGE ==========")
print(df["fraudulent"].value_counts(normalize=True) * 100)
