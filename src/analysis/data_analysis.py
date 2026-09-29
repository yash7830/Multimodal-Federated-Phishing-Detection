import pandas as pd
from pathlib import Path

# Dataset folders
PROJECT_ROOT = Path(__file__).resolve().parents[2]

dataset_path = PROJECT_ROOT / "dataset"

files = {
    "PDF_All": dataset_path / "PDF" / "PDF_All_features.csv",
    "PDF_Top10": dataset_path / "PDF" / "PDF_Top10_features.csv",

    "HTML_All": dataset_path / "HTML" / "HTML_All_Features.csv",
    "HTML_Top13": dataset_path / "HTML" / "HTML_Top13_Features.csv",

    "Word_All": dataset_path / "Word" / "Word_All_features.csv",
    "Word_Top10": dataset_path / "Word" / "Word_Top10_Features.csv",

    "Excel_All": dataset_path / "Excel" / "Excel_All_Features.csv",
    "Excel_Top10": dataset_path / "Excel" / "Excel_Top10_Features.csv",
}


print("=" * 70)
print("CIC-Trap4Phish DATASET ANALYSIS")
print("=" * 70)


summary = []

for name, file_path in files.items():

    print(f"\n{'-' * 70}")
    print(f"Dataset: {name}")
    print(f"File: {file_path}")

    if not file_path.exists():
        print("ERROR: File not found!")
        continue

    # Load CSV
    df = pd.read_csv(file_path)

    # Basic information
    rows, columns = df.shape

    # Number of feature columns
    feature_columns = [col for col in df.columns if col not in ["filename", "label"]]

    # Label information
    if "label" in df.columns:
        benign = (df["label"] == 0).sum()
        malicious = (df["label"] == 1).sum()
    else:
        benign = "N/A"
        malicious = "N/A"

    # Missing values
    missing_values = df.isnull().sum().sum()

    # Duplicate rows
    duplicates = df.duplicated().sum()

    # Print information
    print(f"Rows:              {rows}")
    print(f"Columns:           {columns}")
    print(f"Features:          {len(feature_columns)}")
    print(f"Benign (0):        {benign}")
    print(f"Malicious (1):     {malicious}")
    print(f"Missing values:    {missing_values}")
    print(f"Duplicate rows:    {duplicates}")

    # Save summary
    summary.append({
        "Dataset": name,
        "Rows": rows,
        "Columns": columns,
        "Features": len(feature_columns),
        "Benign": benign,
        "Malicious": malicious,
        "Missing Values": missing_values,
        "Duplicates": duplicates
    })


# Create summary table
summary_df = pd.DataFrame(summary)

print("\n\n")
print("=" * 70)
print("OVERALL DATASET SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))