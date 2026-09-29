import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

file_path = PROJECT_ROOT / "dataset" / "PDF" / "PDF_Top10_features.csv"

df = pd.read_csv(file_path)

feature_cols = [col for col in df.columns if col != "label"]

print("=" * 70)
print("PDF TOP10 DUPLICATE / FEATURE PATTERN ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Unique feature combinations
# --------------------------------------------------

unique_combinations = df[feature_cols].drop_duplicates()

print("\nTotal samples:", len(df))
print("Unique feature combinations:", len(unique_combinations))
print("Repeated feature combinations:",
      len(df) - len(unique_combinations))


# --------------------------------------------------
# 2. Feature combinations appearing in both classes
# --------------------------------------------------

grouped = (
    df.groupby(feature_cols)["label"]
    .nunique()
)

mixed = grouped[grouped > 1]

print("\nFeature combinations appearing in BOTH classes:")
print(len(mixed))


# --------------------------------------------------
# 3. Valid PDF header distribution
# --------------------------------------------------

print("\nValid PDF header distribution:")
print(df["valid_pdf_header"].value_counts())

print("\nValid PDF header by label:")
print(pd.crosstab(df["valid_pdf_header"], df["label"]))


# --------------------------------------------------
# 4. Rows with invalid PDF header
# --------------------------------------------------

invalid_header = df[df["valid_pdf_header"] == 0]

print("\nRows with invalid PDF header:")
print(len(invalid_header))

print("\nInvalid PDF header by label:")
print(invalid_header["label"].value_counts())


# --------------------------------------------------
# 5. Most common feature combinations
# --------------------------------------------------

print("\nTop 10 most common feature combinations:")

common = (
    df.groupby(feature_cols)
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print(common)