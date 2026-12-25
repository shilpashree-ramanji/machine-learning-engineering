
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. CREATE A SAMPLE DATASET
# --------------------------------------------------

data = {
    "area_sqft": [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800],
    "bedrooms": [2, 2, 3, 3, 3, 4, 4, 4],
    "age_years": [10, 8, 5, 4, 3, 2, 1, 1],
    "location": [
        "City",
        "Suburb",
        "City",
        "Suburb",
        "City",
        "Suburb",
        "City",
        "Suburb",
    ],
    "price_lakhs": [45, 50, 65, 72, 85, 95, 110, 125],
}

df = pd.DataFrame(data)

print("\n========== ORIGINAL DATASET ==========")
print(df)


# --------------------------------------------------
# 2. UNDERSTAND THE DATASET
# --------------------------------------------------

print("\n========== DATASET SHAPE ==========")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== DATASET INFORMATION ==========")
df.info()


# --------------------------------------------------
# 3. EXPLORE THE DATA
# --------------------------------------------------

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())


# --------------------------------------------------
# 4. IDENTIFY FEATURES AND TARGET
# --------------------------------------------------

# Features: Input variables used by the ML model
X = df.drop(columns=["price_lakhs"])

# Target: Value the model is expected to predict
y = df["price_lakhs"]

print("\n========== FEATURES ==========")
print(X)

print("\n========== TARGET ==========")
print(y)


# --------------------------------------------------
# 5. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

numerical_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n========== NUMERICAL FEATURES ==========")
print(numerical_features)

print("\n========== CATEGORICAL FEATURES ==========")
print(categorical_features)


# --------------------------------------------------
# 6. UNDERSTAND INDIVIDUAL SAMPLES
# --------------------------------------------------

sample = X.iloc[0]

print("\n========== FIRST SAMPLE ==========")
print(sample)

print("\n========== FIRST SAMPLE TARGET ==========")
print(y.iloc[0])


# --------------------------------------------------
# 7. BASIC FEATURE ANALYSIS
# --------------------------------------------------

print("\n========== FEATURE CORRELATION ==========")

numeric_df = df.select_dtypes(include=np.number)

print(numeric_df.corr())


# --------------------------------------------------
# 8. FINAL DATASET SUMMARY
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")

print(f"Total samples: {len(df)}")
print(f"Total features: {X.shape[1]}")
print(f"Target variable: price_lakhs")
print(f"Numerical features: {len(numerical_features)}")
print(f"Categorical features: {len(categorical_features)}")

print("\nImplementation 01 completed successfully!")
