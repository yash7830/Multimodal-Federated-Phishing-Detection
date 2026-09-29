from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.impute import SimpleImputer


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "PDF": {
        "all": PROJECT_ROOT / "dataset/PDF/PDF_All_features.csv",
        "top": PROJECT_ROOT / "dataset/PDF/PDF_Top10_features.csv",
        "top_n": 10
    },

    "HTML": {
        "all": PROJECT_ROOT / "dataset/HTML/HTML_All_Features.csv",
        "top": PROJECT_ROOT / "dataset/HTML/HTML_Top13_Features.csv",
        "top_n": 13
    },

    "Word": {
        "all": PROJECT_ROOT / "dataset/Word/Word_All_features.csv",
        "top": PROJECT_ROOT / "dataset/Word/Word_Top10_Features.csv",
        "top_n": 10
    },

    "Excel": {
        "all": PROJECT_ROOT / "dataset/Excel/Excel_All_Features.csv",
        "top": PROJECT_ROOT / "dataset/Excel/Excel_Top10_Features.csv",
        "top_n": 10
    }
}

RANDOM_STATE = 42


# ============================================================
# Prepare Features
# ============================================================

def prepare_features(df):

    # Label is the target, not a feature
    drop_columns = ["label"]

    # Remove identifier / path / filename columns
    for col in df.columns:

        col_lower = col.lower()

        if (
            "file" in col_lower
            or "path" in col_lower
            or "name" in col_lower
        ):
            drop_columns.append(col)

    # Remove duplicate column names from the list
    drop_columns = list(set(drop_columns))

    X = df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    return X


# ============================================================
# Main
# ============================================================

for modality, paths in DATASETS.items():

    print("\n" + "=" * 80)
    print(f"{modality} - FEATURE SELECTION LEAKAGE CHECK")
    print("=" * 80)

    # --------------------------------------------------------
    # Load All Features
    # --------------------------------------------------------

    df = pd.read_csv(paths["all"])

    X = prepare_features(df)
    y = df["label"]

    print("\nOriginal feature columns:", X.shape[1])

    # --------------------------------------------------------
    # Show non-numeric columns
    # --------------------------------------------------------

    non_numeric_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    print("\nNon-numeric columns:")
    print(non_numeric_columns)

    # --------------------------------------------------------
    # Keep only numeric features
    # --------------------------------------------------------

    X = X.select_dtypes(
        include=np.number
    )

    print("\nNumeric features used:", X.shape[1])

    # --------------------------------------------------------
    # Replace infinite values
    # --------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Train/Test split FIRST
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(
        f"\nTraining samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )

    # --------------------------------------------------------
    # Imputation fitted ONLY on training data
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    print(
        "\nMissing values after training-only imputation:"
    )

    print(
        "Train:",
        X_train_imp.isnull().sum().sum()
    )

    print(
        "Test :",
        X_test_imp.isnull().sum().sum()
    )

    # --------------------------------------------------------
    # Feature Selection using TRAINING DATA ONLY
    # --------------------------------------------------------

    selector = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print(
        "\nTraining feature-selection Random Forest..."
    )

    selector.fit(
        X_train_imp,
        y_train
    )

    # Feature importance
    importance = pd.Series(
        selector.feature_importances_,
        index=X_train_imp.columns
    ).sort_values(
        ascending=False
    )

    top_n = paths["top_n"]

    selected_features = (
        importance
        .head(top_n)
        .index
        .tolist()
    )

    print(
        f"\nTop {top_n} features selected "
        "from TRAINING DATA ONLY:"
    )

    for rank, feature in enumerate(
        selected_features,
        start=1
    ):

        print(
            f"{rank:2d}. "
            f"{feature:<40} "
            f"{importance[feature]:.6f}"
        )

    # --------------------------------------------------------
    # Keep selected features
    # --------------------------------------------------------

    X_train_selected = (
        X_train_imp[selected_features]
    )

    X_test_selected = (
        X_test_imp[selected_features]
    )

    # --------------------------------------------------------
    # Train final classifier
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print(
        "\nTraining final Random Forest "
        "using training-selected features..."
    )

    model.fit(
        X_train_selected,
        y_train
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test_selected
    )

    y_probability = model.predict_proba(
        X_test_selected
    )[:, 1]

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    print(
        "\n" + "-" * 80
    )

    print(
        "TRAIN-ONLY FEATURE SELECTION PERFORMANCE"
    )

    print(
        "-" * 80
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1       : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    # --------------------------------------------------------
    # Compare with author's provided Top features
    # --------------------------------------------------------

    top_df = pd.read_csv(
        paths["top"]
    )

    provided_features = [
        col
        for col in top_df.columns
        if col not in [
            "label",
            "file_name",
            "filename"
        ]
    ]

    # Only compare features that are also numeric
    provided_features_numeric = [
        col
        for col in provided_features
        if col in X.columns
    ]

    overlap = (
        set(selected_features)
        &
        set(provided_features_numeric)
    )

    print(
        "\n" + "-" * 80
    )

    print(
        "FEATURE SELECTION COMPARISON"
    )

    print(
        "-" * 80
    )

    print(
        "Provided Top-feature count:",
        len(provided_features_numeric)
    )

    print(
        "Training-selected count:",
        len(selected_features)
    )

    print(
        "Feature overlap:",
        len(overlap)
    )

    print(
        f"Overlap percentage: "
        f"{(len(overlap) / top_n) * 100:.2f}%"
    )

    print(
        "\nProvided Top features:"
    )

    for feature in provided_features_numeric:
        print(
            f"  - {feature}"
        )

    print(
        "\nTraining-selected features:"
    )

    for feature in selected_features:
        print(
            f"  - {feature}"
        )

    print(
        "\n" + "=" * 80
    )