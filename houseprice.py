import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = "train.csv"
df = pd.read_csv(file_path)

print("Initial Dataset Shape:", df.shape)
print("First 5 rows:")
print(df.head())

print("Missing Values Count:")
missing_values = df.isnull().sum()
print(missing_values)

missing_values = missing_values[missing_values > 0]

if not missing_values.empty:
    plt.figure(figsize=(10, 5))
    missing_values.plot(kind="bar")
    plt.title("Missing Values Per Column")
    plt.xlabel("Columns")
    plt.ylabel("Missing Count")
    plt.tight_layout()
    plt.show()

threshold = 0.6
missing_ratio = df.isnull().mean()
columns_to_drop = missing_ratio[missing_ratio > threshold].index
df.drop(columns=columns_to_drop, inplace=True)

print("Dropped Columns:")
print(list(columns_to_drop))

numerical_columns = df.select_dtypes(include=[np.number]).columns
for col in numerical_columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

categorical_columns = df.select_dtypes(include=["object"]).columns
for col in categorical_columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

print("Missing Values After Cleaning:")
print(df.isnull().sum())

print("Final Dataset Shape:", df.shape)

output_file = "cleaned_dataset.csv"
df.to_csv(output_file, index=False)

print("Cleaned dataset saved as:", output_file)

print("Dataset Info:")
df.info()

print("Data Cleaning Completed Successfully")
