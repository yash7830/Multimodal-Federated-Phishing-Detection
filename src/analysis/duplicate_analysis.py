import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

file_path = PROJECT_ROOT / "dataset" / "PDF" / "PDF_Top10_features.csv"

df = pd.read_csv(file_path)

feature_cols = [col for col in df.columns if col != "label"]

duplicates = df[df.duplicated(subset=feature_cols, keep=False)]

print("Total rows:", len(df))
print("Duplicate feature rows:", len(duplicates))

print("\nDuplicate rows by label:")
print(duplicates["label"].value_counts())

print("\nExamples:")
print(duplicates.head(20).to_string(index=False))