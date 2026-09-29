import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

dataset_path = PROJECT_ROOT / "dataset"

files = {
    "PDF_Top10": dataset_path / "PDF" / "PDF_Top10_features.csv",
    "HTML_Top13": dataset_path / "HTML" / "HTML_Top13_Features.csv",
    "Word_Top10": dataset_path / "Word" / "Word_Top10_Features.csv",
    "Excel_Top10": dataset_path / "Excel" / "Excel_Top10_Features.csv",
}


for name, file_path in files.items():

    print("\n" + "=" * 80)
    print(f"{name}")
    print("=" * 80)

    df = pd.read_csv(file_path)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nUnique Values:")
    print(df.nunique())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nFirst 5 Rows:")
    print(df.head().to_string())