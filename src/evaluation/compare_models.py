"""
CIC-Trap4Phish — unified evaluation and comparison of the four final models.

    1. Random Forest    centralized ML baseline
    2. XGBoost          centralized ML baseline
    3. MFL FedAvg       federated baseline
    4. MFL FedProx      proposed model

All four are scored on the SAME test sets (3,860 PDF + 4,000 HTML +
4,000 Word + 4,000 Excel = 15,860 samples), because every component
draws its split from `cic_trap4phish_mfl.data`.

The "Pooled" row concatenates the four per-modality test sets and scores
them once. The modality datasets are NOT paired at sample level, so
pooling means "score every test document once, whatever its type" — it
is not fusion of one document's four views.

This script does not train anything. It reads the baselines' saved
metrics and re-runs the two preserved MFL checkpoints in inference mode
to recover their pooled predictions for the confusion matrices.

Outputs
-------
    results/comparison/model_comparison.csv
    results/comparison/model_comparison_per_modality.csv
    results/comparison/{accuracy,precision,recall,f1,roc_auc}_comparison.png
    results/comparison/overall_comparison.png
    results/comparison/confusion_matrices.png
    results/mfl_{fedavg,fedprox}/predictions/pooled.csv

Missing metrics are written as empty cells, never invented.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "fl-multimodal"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cic_trap4phish_mfl.data import get_global_test_data  # noqa: E402
from cic_trap4phish_mfl.model import MultiModalMFLModel  # noqa: E402

# --------------------------------------------------------------------
# Canonical ordering — used by every table and every graph.
# --------------------------------------------------------------------

MODEL_ORDER = ["Random Forest", "XGBoost", "MFL FedAvg", "MFL FedProx"]

MODALITIES = ("PDF", "HTML", "Word", "Excel")

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]

METRIC_LABEL = {
    "Accuracy": "Accuracy",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1": "F1-score",
    "ROC_AUC": "ROC-AUC",
}

# Colour-blind-safe; the proposed model is the darkest so it reads first.
MODEL_COLOR = {
    "Random Forest": "#9ecae1",
    "XGBoost": "#6baed6",
    "MFL FedAvg": "#fdae6b",
    "MFL FedProx": "#e6550d",
}

RESULTS = PROJECT_ROOT / "results"
COMPARISON = RESULTS / "comparison"

MFL_CHECKPOINTS = {
    "MFL FedAvg": RESULTS / "mfl_fedavg" / "mfl_fedavg_global_model.pt",
    "MFL FedProx": RESULTS / "mfl_fedprox" / "mfl_fedprox_global_model.pt",
}

BASELINE_DIRS = {
    "Random Forest": RESULTS / "random_forest",
    "XGBoost": RESULTS / "xgboost",
}


# ====================================================================
# MFL inference — recover pooled predictions from preserved checkpoints
# ====================================================================


def mfl_pooled_predictions(model_name: str) -> pd.DataFrame | None:
    """
    Run a preserved MFL checkpoint over the four modality test sets.

    Returns pooled predictions, or None if the checkpoint is absent.
    Nothing is retrained and no checkpoint is written.
    """

    checkpoint = MFL_CHECKPOINTS[model_name]

    if not checkpoint.exists():
        print(f"  [MISSING] {model_name}: no checkpoint at {checkpoint}")
        return None

    model = MultiModalMFLModel()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    frames = []

    for modality in MODALITIES:

        X_test, y_test = get_global_test_data(modality)

        with torch.no_grad():
            logits = model.forward_single(
                modality,
                torch.tensor(X_test, dtype=torch.float32),
            )
            probs = torch.sigmoid(logits).cpu().numpy().ravel()

        frames.append(
            pd.DataFrame(
                {
                    "modality": modality,
                    "y_true": y_test.astype(int),
                    "y_pred": (probs >= 0.5).astype(int),
                    "y_prob_malicious": probs,
                }
            )
        )

    pooled = pd.concat(frames, ignore_index=True)

    out_dir = checkpoint.parent / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(out_dir / "pooled.csv", index=False)

    return pooled


def score_frame(df: pd.DataFrame) -> dict:
    """Five metrics from a predictions frame."""

    return {
        "Accuracy": accuracy_score(df.y_true, df.y_pred),
        "Precision": precision_score(df.y_true, df.y_pred, zero_division=0),
        "Recall": recall_score(df.y_true, df.y_pred, zero_division=0),
        "F1": f1_score(df.y_true, df.y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(df.y_true, df.y_prob_malicious),
    }


# ====================================================================
# Assemble the comparison table
# ====================================================================


def collect() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gather pooled + per-modality metrics and pooled predictions."""

    pooled_rows = []
    per_modality_rows = []
    predictions: dict[str, pd.DataFrame] = {}

    print()
    print("Collecting results")
    print("-" * 78)

    # ---- traditional baselines: read what train_baselines.py saved ----

    for model_name, directory in BASELINE_DIRS.items():

        metrics_file = directory / "metrics.csv"
        pred_file = directory / "predictions" / "pooled.csv"

        if not metrics_file.exists():
            print(f"  [MISSING] {model_name}: {metrics_file} not found")
            pooled_rows.append({"Model": model_name, "Samples": pd.NA})
            continue

        df = pd.read_csv(metrics_file)

        pooled = df[df["Evaluation"] == "Pooled"]
        if pooled.empty:
            print(f"  [MISSING] {model_name}: no pooled row")
            pooled_rows.append({"Model": model_name, "Samples": pd.NA})
        else:
            row = pooled.iloc[0]
            pooled_rows.append(
                {
                    "Model": model_name,
                    "Samples": int(row["Samples"]),
                    **{m: float(row[m]) for m in METRICS},
                }
            )
            print(f"  [OK]      {model_name}: pooled from {metrics_file.name}")

        for _, r in df[df["Evaluation"] == "Per-Modality"].iterrows():
            per_modality_rows.append(
                {
                    "Model": model_name,
                    "Modality": r["Modality"],
                    "Samples": int(r["Samples"]),
                    **{m: float(r[m]) for m in METRICS},
                }
            )

        if pred_file.exists():
            predictions[model_name] = pd.read_csv(pred_file)

    # ---- federated models: re-run preserved checkpoints ----

    for model_name in ("MFL FedAvg", "MFL FedProx"):

        pooled = mfl_pooled_predictions(model_name)

        if pooled is None:
            pooled_rows.append({"Model": model_name, "Samples": pd.NA})
            continue

        predictions[model_name] = pooled

        pooled_rows.append(
            {
                "Model": model_name,
                "Samples": int(len(pooled)),
                **score_frame(pooled),
            }
        )

        for modality in MODALITIES:
            subset = pooled[pooled.modality == modality]
            per_modality_rows.append(
                {
                    "Model": model_name,
                    "Modality": modality,
                    "Samples": int(len(subset)),
                    **score_frame(subset),
                }
            )

        print(f"  [OK]      {model_name}: re-ran preserved checkpoint")

    comparison = pd.DataFrame(pooled_rows)
    comparison["Model"] = pd.Categorical(
        comparison["Model"], categories=MODEL_ORDER, ordered=True
    )
    comparison = comparison.sort_values("Model").reset_index(drop=True)

    for m in METRICS:
        if m not in comparison.columns:
            comparison[m] = pd.NA

    comparison = comparison[["Model", "Samples", *METRICS]]

    per_modality = pd.DataFrame(per_modality_rows)
    if not per_modality.empty:
        per_modality["Model"] = pd.Categorical(
            per_modality["Model"], categories=MODEL_ORDER, ordered=True
        )
        per_modality = per_modality.sort_values(
            ["Model", "Modality"]
        ).reset_index(drop=True)

    return comparison, per_modality, predictions


# ====================================================================
# Graphs
# ====================================================================


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#333333", labelsize=9)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e8e8e8", linewidth=0.8)


def single_metric_chart(df: pd.DataFrame, metric: str) -> Path | None:
    """One bar chart for one metric across the four models."""

    present = df[df[metric].notna()]

    if present.empty:
        print(f"  [SKIP] {metric}: no measured values")
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)

    models = present["Model"].astype(str).tolist()
    values = present[metric].astype(float).tolist()
    colors = [MODEL_COLOR[m] for m in models]

    bars = ax.bar(models, values, color=colors, width=0.6,
                  edgecolor="white", linewidth=1.2)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="600",
            color="#222222",
        )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel(METRIC_LABEL[metric], fontsize=10)
    ax.set_title(
        f"{METRIC_LABEL[metric]} — final model comparison",
        fontsize=12,
        fontweight="600",
        pad=12,
    )
    style_axis(ax)

    missing = df[df[metric].isna()]["Model"].astype(str).tolist()
    if missing:
        ax.text(
            0.5, -0.18,
            "not evaluated: " + ", ".join(missing),
            transform=ax.transAxes, ha="center", fontsize=8, color="#999999",
        )

    fig.tight_layout()

    name = "roc_auc" if metric == "ROC_AUC" else metric.lower()
    path = COMPARISON / f"{name}_comparison.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return path


def overall_chart(df: pd.DataFrame) -> Path:
    """Grouped bars: all five metrics for all four models."""

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200)

    models = df["Model"].astype(str).tolist()
    n_models = len(models)
    width = 0.8 / n_models
    x = np.arange(len(METRICS))

    for i, model in enumerate(models):
        row = df[df["Model"].astype(str) == model].iloc[0]
        values = [
            float(row[m]) if pd.notna(row[m]) else 0.0
            for m in METRICS
        ]
        offset = (i - (n_models - 1) / 2) * width

        bars = ax.bar(
            x + offset, values, width * 0.92,
            label=model, color=MODEL_COLOR[model],
            edgecolor="white", linewidth=0.8,
        )

        for bar, value, metric in zip(bars, values, METRICS):
            if pd.isna(row[metric]):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.010,
                f"{value:.3f}",
                ha="center", va="bottom", fontsize=7, color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABEL[m] for m in METRICS], fontsize=10)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(
        "CIC-Trap4Phish — final model comparison (pooled, 15,860 test samples)",
        fontsize=12.5, fontweight="600", pad=14,
    )
    ax.legend(
        loc="lower right", frameon=False, fontsize=9, ncol=4,
        bbox_to_anchor=(1.0, -0.20),
    )
    style_axis(ax)

    fig.tight_layout()
    path = COMPARISON / "overall_comparison.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return path


def confusion_matrix_grid(predictions: dict) -> Path | None:
    """One confusion matrix per model, on the pooled test set."""

    available = [m for m in MODEL_ORDER if m in predictions]

    if not available:
        print("  [SKIP] confusion matrices: no predictions available")
        return None

    fig, axes = plt.subplots(
        1, len(available), figsize=(4.0 * len(available), 4.2), dpi=200
    )

    if len(available) == 1:
        axes = [axes]

    for ax, model in zip(axes, available):

        df = predictions[model]
        cm = confusion_matrix(df.y_true, df.y_pred)

        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

        threshold = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=11, fontweight="600",
                    color="white" if cm[i, j] > threshold else "#222222",
                )

        accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()

        ax.set_title(f"{model}\nacc {accuracy:.4f}", fontsize=10.5,
                     fontweight="600", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benign", "Malicious"], fontsize=8.5)
        ax.set_yticklabels(["Benign", "Malicious"], fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        "Confusion matrices — pooled test set (15,860 samples)",
        fontsize=12.5, fontweight="600", y=1.02,
    )
    fig.tight_layout()

    path = COMPARISON / "confusion_matrices.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return path


MODEL_DIR = {
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
    "MFL FedAvg": "mfl_fedavg",
    "MFL FedProx": "mfl_fedprox",
}


def per_model_confusion(predictions: dict) -> list[Path]:
    """Write each model's own confusion matrix into its results folder."""

    written = []

    for model, df in predictions.items():

        out_dir = RESULTS / MODEL_DIR[model]
        out_dir.mkdir(parents=True, exist_ok=True)

        cm = confusion_matrix(df.y_true, df.y_pred)

        np.savetxt(
            out_dir / "confusion_matrix.csv",
            cm,
            fmt="%d",
            delimiter=",",
            header="pred_benign,pred_malicious",
            comments="",
        )

        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

        threshold = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center",
                    fontsize=12, fontweight="600",
                    color="white" if cm[i, j] > threshold else "#222222",
                )

        accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()

        ax.set_title(
            f"{model}\npooled test set — acc {accuracy:.4f}",
            fontsize=11, fontweight="600", pad=10,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benign", "Malicious"], fontsize=9)
        ax.set_yticklabels(["Benign", "Malicious"], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9.5)
        ax.set_ylabel("Actual", fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

        fig.tight_layout()

        path = out_dir / "confusion_matrix.png"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        written.append(path)

    return written


def per_modality_chart(df: pd.DataFrame) -> Path | None:
    """F1 per modality, grouped by model."""

    if df.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)

    models = [m for m in MODEL_ORDER if m in df["Model"].astype(str).values]
    width = 0.8 / len(models)
    x = np.arange(len(MODALITIES))

    for i, model in enumerate(models):
        sub = df[df["Model"].astype(str) == model].set_index("Modality")
        values = [
            float(sub.loc[m, "F1"]) if m in sub.index else 0.0
            for m in MODALITIES
        ]
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(x + offset, values, width * 0.9, label=model,
               color=MODEL_COLOR[model], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODALITIES, fontsize=10)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("F1-score", fontsize=10)
    ax.set_title("F1-score by modality", fontsize=12.5, fontweight="600", pad=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=4,
              bbox_to_anchor=(1.0, -0.22))
    style_axis(ax)

    fig.tight_layout()
    path = COMPARISON / "per_modality_f1.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return path


# ====================================================================
# MAIN
# ====================================================================


def main() -> None:

    COMPARISON.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 78)
    print("CIC-Trap4Phish — UNIFIED MODEL COMPARISON")
    print("=" * 78)

    comparison, per_modality, predictions = collect()

    comparison_path = COMPARISON / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    per_modality_path = COMPARISON / "model_comparison_per_modality.csv"
    per_modality.to_csv(per_modality_path, index=False)

    print()
    print("POOLED COMPARISON")
    print("-" * 78)
    print(comparison.to_string(index=False))

    incomplete = comparison[comparison[METRICS].isna().any(axis=1)]
    if not incomplete.empty:
        print()
        print("NOT EVALUATED (left blank, not estimated):")
        for name in incomplete["Model"].astype(str):
            print(f"  - {name}")

    print()
    print("GRAPHS")
    print("-" * 78)

    written = []

    for metric in METRICS:
        path = single_metric_chart(comparison, metric)
        if path:
            written.append(path)

    written.append(overall_chart(comparison))

    cm_path = confusion_matrix_grid(predictions)
    if cm_path:
        written.append(cm_path)

    written.extend(per_model_confusion(predictions))

    pm_path = per_modality_chart(per_modality)
    if pm_path:
        written.append(pm_path)

    for path in written:
        print(f"  {path.relative_to(PROJECT_ROOT)}")

    print()
    print("=" * 78)
    print("COMPARISON COMPLETE")
    print("=" * 78)
    print(f"  {comparison_path.relative_to(PROJECT_ROOT)}")
    print(f"  {per_modality_path.relative_to(PROJECT_ROOT)}")
    print()


if __name__ == "__main__":
    main()
