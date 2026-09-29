import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "PDF": PROJECT_ROOT / "dataset/PDF/PDF_Top10_features.csv",
    "HTML": PROJECT_ROOT / "dataset/HTML/HTML_Top13_Features.csv",
    "Word": PROJECT_ROOT / "dataset/Word/Word_Top10_Features.csv",
    "Excel": PROJECT_ROOT / "dataset/Excel/Excel_Top10_Features.csv",
}

RANDOM_STATE = 42


# ============================================================
# Main analysis
# ============================================================

for modality, file_path in DATASETS.items():

    print("\n" + "=" * 80)
    print(f"{modality} - LEAKAGE / GENERALISATION ANALYSIS")
    print("=" * 80)

    df = pd.read_csv(file_path)

    # Remove identifier and target
    drop_columns = ["label"]

    if "file_name" in df.columns:
        drop_columns.append("file_name")

    if "filename" in df.columns:
        drop_columns.append("filename")

    feature_columns = [
        col for col in df.columns
        if col not in drop_columns
    ]

    X = df[feature_columns]
    y = df["label"]

    print("\nSamples:", len(df))
    print("Features:", len(feature_columns))

    # ========================================================
    # 1. Unique feature vectors
    # ========================================================

    unique_vectors = X.drop_duplicates().shape[0]

    print("\nUnique feature vectors:", unique_vectors)
    print(
        "Repeated feature rows:",
        len(df) - unique_vectors
    )

    # ========================================================
    # 2. Feature-vector groups crossing labels
    # ========================================================

    label_counts = (
        df.groupby(feature_columns)["label"]
        .nunique()
    )

    conflicting_groups = label_counts[label_counts > 1]

    print(
        "\nFeature groups appearing with BOTH labels:",
        len(conflicting_groups)
    )

    # ========================================================
    # 3. File-name duplicate check
    # ========================================================

    filename_column = None

    if "file_name" in df.columns:
        filename_column = "file_name"
    elif "filename" in df.columns:
        filename_column = "filename"

    if filename_column:

        duplicate_names = (
            df[filename_column]
            .duplicated(keep=False)
            .sum()
        )

        unique_names = df[filename_column].nunique()

        print("\nFilename column:", filename_column)
        print("Unique filenames:", unique_names)
        print(
            "Rows with repeated filenames:",
            duplicate_names
        )

    else:

        print("\nNo filename column found.")

    # ========================================================
    # 4. Random split
    # ========================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model_random = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model_random.fit(X_train, y_train)

    pred_random = model_random.predict(X_test)
    prob_random = model_random.predict_proba(X_test)[:, 1]

    print("\nRandom split performance:")

    print(
        "Accuracy :",
        f"{accuracy_score(y_test, pred_random):.4f}"
    )

    print(
        "Precision:",
        f"{precision_score(y_test, pred_random):.4f}"
    )

    print(
        "Recall   :",
        f"{recall_score(y_test, pred_random):.4f}"
    )

    print(
        "F1       :",
        f"{f1_score(y_test, pred_random):.4f}"
    )

    print(
        "ROC-AUC  :",
        f"{roc_auc_score(y_test, prob_random):.4f}"
    )

    # ========================================================
    # 5. Group-aware split
    # ========================================================
    #
    # Samples with exactly the same feature vector are placed
    # in the same group. Therefore identical feature patterns
    # cannot appear in both train and test.
    # ========================================================

    groups = pd.factorize(
        X.astype(str).agg("|".join, axis=1)
    )[0]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train_group = X.iloc[train_indices]
    X_test_group = X.iloc[test_indices]

    y_train_group = y.iloc[train_indices]
    y_test_group = y.iloc[test_indices]

    model_group = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model_group.fit(
        X_train_group,
        y_train_group
    )

    pred_group = model_group.predict(
        X_test_group
    )

    prob_group = model_group.predict_proba(
        X_test_group
    )[:, 1]

    print("\nGroup-aware split performance:")

    print(
        "Accuracy :",
        f"{accuracy_score(y_test_group, pred_group):.4f}"
    )

    print(
        "Precision:",
        f"{precision_score(y_test_group, pred_group):.4f}"
    )

    print(
        "Recall   :",
        f"{recall_score(y_test_group, pred_group):.4f}"
    )

    print(
        "F1       :",
        f"{f1_score(y_test_group, pred_group):.4f}"
    )

    print(
        "ROC-AUC  :",
        f"{roc_auc_score(y_test_group, prob_group):.4f}"
    )