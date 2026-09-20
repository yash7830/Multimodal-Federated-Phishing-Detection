"""
CIC-Trap4Phish — traditional ML baselines (Random Forest + XGBoost).

Trains one model per modality, because the four modalities have
different feature schemas and cannot share a single feature matrix:

    PDF   : 10 features
    HTML  : 13 features
    Word  : 10 features
    Excel : 10 features

METHODOLOGY
-----------
The train/test split and the StandardScaler are imported from
`cic_trap4phish_mfl.data`, the same module the federated experiments
use. This is deliberate: all four final models (Random Forest,
XGBoost, MFL FedAvg, MFL FedProx) are then evaluated on byte-identical
test sets, so the comparison is like-for-like.

Leakage control:
    - the split is stratified and seeded (SEED=42)
    - the scaler is fit on the TRAIN split only, then applied to test
    - no test row participates in fitting anything

POOLED METRIC
-------------
"Pooled" concatenates the per-modality test predictions into one set
of 15,860 samples and scores it once. The federated evaluators compute
their pooled row exactly the same way, which is what makes the
`Model,Accuracy,...` comparison meaningful.

The datasets are NOT paired at sample level across modalities. Pooling
predictions is a way to score every test document once regardless of
its type; it is NOT fusion of one document's four views.

Outputs
-------
    results/random_forest/model/<modality>.joblib
    results/random_forest/predictions/<modality>.csv
    results/random_forest/metrics.csv
    results/xgboost/...   (same layout)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Reuse the federated data layer so splits/scalers are identical.
sys.path.insert(0, str(PROJECT_ROOT / "fl-multimodal"))

import joblib  # noqa: E402

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier  # noqa: E402

from cic_trap4phish_mfl.data import (  # noqa: E402
    DATASETS,
    global_split,
    scaler,
)

SEED = 42

MODALITIES = ("PDF", "HTML", "Word", "Excel")

MODELS = {
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
    ),
    "xgboost": lambda: XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=SEED,
        eval_metric="logloss",
        n_jobs=-1,
    ),
}

DISPLAY_NAME = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def score(y_true, y_pred, y_prob) -> dict:
    """Compute the five comparison metrics."""

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
    }


def run_model(model_key: str) -> pd.DataFrame:
    """Train one model family across all four modalities."""

    out_dir = PROJECT_ROOT / "results" / model_key
    model_dir = out_dir / "model"
    pred_dir = out_dir / "predictions"

    for d in (model_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = []

    pooled_true = []
    pooled_pred = []
    pooled_prob = []

    print()
    print("=" * 78)
    print(f"{DISPLAY_NAME[model_key].upper()} — per-modality training")
    print("=" * 78)

    for modality in MODALITIES:

        X_train, y_train, X_test, y_test = global_split(modality)

        # Scaler is fit on the train split only (inside data.py).
        modality_scaler = scaler(modality)

        X_train_s = modality_scaler.transform(X_train).astype(np.float32)
        X_test_s = modality_scaler.transform(X_test).astype(np.float32)

        model = MODELS[model_key]()
        model.fit(X_train_s, y_train)

        y_prob = model.predict_proba(X_test_s)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = score(y_test, y_pred, y_prob)

        rows.append(
            {
                "Model": DISPLAY_NAME[model_key],
                "Evaluation": "Per-Modality",
                "Modality": modality,
                "Samples": int(len(y_test)),
                **metrics,
            }
        )

        pooled_true.append(y_test)
        pooled_pred.append(y_pred)
        pooled_prob.append(y_prob)

        joblib.dump(model, model_dir / f"{modality}.joblib")

        pd.DataFrame(
            {
                "modality": modality,
                "y_true": y_test.astype(int),
                "y_pred": y_pred,
                "y_prob_malicious": y_prob,
            }
        ).to_csv(pred_dir / f"{modality}.csv", index=False)

        print(
            f"  {modality:6s} n={len(y_test):5d}  "
            f"acc={metrics['Accuracy']:.4f}  "
            f"f1={metrics['F1']:.4f}  "
            f"auc={metrics['ROC_AUC']:.4f}"
        )

    # --------------------------------------------------------------
    # Pooled across all four modality test sets
    # --------------------------------------------------------------

    y_true_all = np.concatenate(pooled_true)
    y_pred_all = np.concatenate(pooled_pred)
    y_prob_all = np.concatenate(pooled_prob)

    pooled_metrics = score(y_true_all, y_pred_all, y_prob_all)

    rows.append(
        {
            "Model": DISPLAY_NAME[model_key],
            "Evaluation": "Pooled",
            "Modality": "ALL",
            "Samples": int(len(y_true_all)),
            **pooled_metrics,
        }
    )

    print(
        f"  {'POOLED':6s} n={len(y_true_all):5d}  "
        f"acc={pooled_metrics['Accuracy']:.4f}  "
        f"f1={pooled_metrics['F1']:.4f}  "
        f"auc={pooled_metrics['ROC_AUC']:.4f}"
    )

    # Pooled predictions drive the confusion matrix in the comparison step.
    pd.DataFrame(
        {
            "modality": np.concatenate(
                [[m] * len(t) for m, t in zip(MODALITIES, pooled_true)]
            ),
            "y_true": y_true_all.astype(int),
            "y_pred": y_pred_all,
            "y_prob_malicious": y_prob_all,
        }
    ).to_csv(pred_dir / "pooled.csv", index=False)

    cm = confusion_matrix(y_true_all, y_pred_all)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)

    print(f"  saved -> {out_dir.relative_to(PROJECT_ROOT)}")

    return df


def main() -> None:

    print()
    print("=" * 78)
    print("CIC-Trap4Phish — TRADITIONAL ML BASELINES")
    print("=" * 78)
    print("Split and scaler imported from cic_trap4phish_mfl.data")
    print("so all four final models share identical test sets.")

    for modality in MODALITIES:
        n_features = len(DATASETS[modality]["features"])
        print(f"  {modality:6s} {n_features} features")

    frames = [run_model(key) for key in MODELS]

    combined = pd.concat(frames, ignore_index=True)

    comparison_dir = PROJECT_ROOT / "results" / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    output = comparison_dir / "baseline_metrics.csv"
    combined.to_csv(output, index=False)

    print()
    print("=" * 78)
    print("BASELINES COMPLETE")
    print("=" * 78)
    print(combined.to_string(index=False))
    print()
    print(f"Saved: {output.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
