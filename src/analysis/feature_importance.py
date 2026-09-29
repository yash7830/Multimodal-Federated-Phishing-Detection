from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

file_path = PROJECT_ROOT / "dataset" / "PDF" / "PDF_Top10_features.csv"

df = pd.read_csv(file_path)


# --------------------------------------------------
# Separate features and target
# --------------------------------------------------

X = df.drop(columns=["label"])
y = df["label"]


# --------------------------------------------------
# Train/Test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# Random Forest
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# --------------------------------------------------
# Feature importance
# --------------------------------------------------

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)


print("=" * 70)
print("PDF TOP10 - RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

print("\nFeature importance:")
print(importance)


# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(10, 6))

importance.sort_values().plot(
    kind="barh"
)

plt.title("PDF Top10 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()

output_dir = PROJECT_ROOT / "results" / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "pdf_feature_importance.png",
    dpi=300
)

plt.show()

