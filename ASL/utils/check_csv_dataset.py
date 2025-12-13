"""
Check the structure of the CSV dataset
"""
import pandas as pd
import numpy as np

# Check training CSV
train_csv = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_MINST\sign_mnist_train.csv"
print("Checking training CSV...")
df_train = pd.read_csv(train_csv, nrows=10)
print(f"Columns: {df_train.columns.tolist()}")
print(f"Shape (first 10 rows): {df_train.shape}")
print(f"First row sample:")
print(df_train.iloc[0].head(10))

# Check if label column exists
if 'label' in df_train.columns:
    print(f"\nLabel column found. Unique labels (first 10): {df_train['label'].unique()[:10]}")
    print(f"Number of unique labels: {df_train['label'].nunique()}")

# Check full dataset size
print("\nChecking full dataset...")
df_full = pd.read_csv(train_csv)
print(f"Full dataset shape: {df_full.shape}")
print(f"Number of unique labels: {df_full['label'].nunique()}")
print(f"Label distribution:")
print(df_full['label'].value_counts().sort_index())

