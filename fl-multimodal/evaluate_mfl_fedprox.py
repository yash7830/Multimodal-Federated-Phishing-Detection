"""
CIC-Trap4Phish
Final evaluation of the Multimodal Federated Learning FedProx model.

Evaluation strategy:

    PDF test set
    HTML test set
    Word test set
    Excel test set

Each modality is evaluated using its own encoder and the shared
classifier.

Because the four datasets are NOT sample-aligned, we do not
artificially combine unrelated rows across modalities.

We additionally report a pooled score across all modality test
samples, where each test sample contributes equally.

Model:
    results/mfl_fedprox/mfl_fedprox_global_model.pt

Output:
    results/mfl_fedprox/mfl_fedprox_test_results.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

_FL_ROOT = Path(__file__).resolve().parent
if str(_FL_ROOT) not in sys.path:
    sys.path.insert(0, str(_FL_ROOT))

from cic_trap4phish_mfl.data import (
    get_global_test_data,
)

from cic_trap4phish_mfl.model import (
    MultiModalMFLModel,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "mfl_fedprox"
)

MODEL_PATH = (
    RESULTS_DIR
    / "mfl_fedprox_global_model.pt"
)

OUTPUT_PATH = (
    RESULTS_DIR
    / "mfl_fedprox_test_results.csv"
)


# ============================================================
# MODALITIES
# ============================================================

MODALITIES = (
    "PDF",
    "HTML",
    "Word",
    "Excel",
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    # ROC-AUC requires both classes to be present.
    if len(
        np.unique(y_true)
    ) == 2:

        roc_auc = roc_auc_score(
            y_true,
            probabilities,
        )

    else:

        roc_auc = float("nan")

    return {
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "ROC-AUC": float(roc_auc),
    }


# ============================================================
# EVALUATE ONE MODALITY
# ============================================================

def evaluate_modality(
    model: MultiModalMFLModel,
    modality: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:

    X_test, y_test = (
        get_global_test_data(
            modality
        )
    )

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=DEVICE,
    )

    model.eval()

    with torch.no_grad():

        logits = (
            model.forward_single(
                modality,
                X_tensor,
            )
        )

        probabilities = (
            torch.sigmoid(
                logits
            )
            .detach()
            .cpu()
            .numpy()
        )

    metrics = calculate_metrics(
        y_test,
        probabilities,
    )

    return (
        metrics,
        y_test.astype(int),
        probabilities,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print("=" * 80)
    print(
        "CIC-Trap4Phish — "
        "MULTIMODAL FEDPROX GLOBAL TEST EVALUATION"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "MFL FedProx global model not found:\n"
            f"{MODEL_PATH}"
        )

    print(
        f"[MODEL] Loading:\n{MODEL_PATH}"
    )

    print(
        f"[DEVICE] {DEVICE}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = (
        MultiModalMFLModel()
        .to(DEVICE)
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    print(
        "[MODEL] Global MFL FedProx model loaded successfully."
    )

    # --------------------------------------------------------
    # Containers for pooled evaluation
    # --------------------------------------------------------

    all_y_true = []
    all_probabilities = []

    rows = []

    # --------------------------------------------------------
    # Evaluate each modality
    # --------------------------------------------------------

    for modality in MODALITIES:

        print()
        print(
            "-" * 80
        )

        print(
            f"[TEST] Evaluating {modality}"
        )

        (
            metrics,
            y_true,
            probabilities,
        ) = evaluate_modality(
            model,
            modality,
        )

        all_y_true.append(
            y_true
        )

        all_probabilities.append(
            probabilities
        )

        print(
            f"[TEST] {modality} samples: "
            f"{len(y_true)}"
        )

        print(
            f"Accuracy     : "
            f"{metrics['Accuracy']:.4%}"
        )

        print(
            f"Precision    : "
            f"{metrics['Precision']:.4%}"
        )

        print(
            f"Recall       : "
            f"{metrics['Recall']:.4%}"
        )

        print(
            f"F1-score     : "
            f"{metrics['F1']:.4%}"
        )

        print(
            f"ROC-AUC      : "
            f"{metrics['ROC-AUC']:.4%}"
        )

        rows.append(
            {
                "Experiment":
                    "MFL FedProx",

                "Evaluation":
                    "Per-Modality",

                "Modality":
                    modality,

                "Samples":
                    len(y_true),

                **metrics,
            }
        )

    # ========================================================
    # POOLED EVALUATION
    # ========================================================

    pooled_y_true = np.concatenate(
        all_y_true
    )

    pooled_probabilities = np.concatenate(
        all_probabilities
    )

    pooled_metrics = calculate_metrics(
        pooled_y_true,
        pooled_probabilities,
    )

    print()
    print("=" * 80)
    print(
        "POOLED TEST RESULT"
    )
    print("=" * 80)

    print(
        "[TEST] Total pooled samples: "
        f"{len(pooled_y_true)}"
    )

    print(
        f"Accuracy     : "
        f"{pooled_metrics['Accuracy']:.4%}"
    )

    print(
        f"Precision    : "
        f"{pooled_metrics['Precision']:.4%}"
    )

    print(
        f"Recall       : "
        f"{pooled_metrics['Recall']:.4%}"
    )

    print(
        f"F1-score     : "
        f"{pooled_metrics['F1']:.4%}"
    )

    print(
        f"ROC-AUC      : "
        f"{pooled_metrics['ROC-AUC']:.4%}"
    )

    print("=" * 80)

    rows.append(
        {
            "Experiment": 
                "MFL FedProx",

            "Evaluation":
                "Pooled",

            "Modality":
                "ALL",

            "Samples":
                len(pooled_y_true),

            **pooled_metrics,
        }
    )

    # ========================================================
    # SAVE
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(
        rows
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print(
        f"[RESULTS] Saved:\n{OUTPUT_PATH}"
    )

    print()
    print(
        results_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 80)
    print(
        "MFL FEDPROX GLOBAL TEST EVALUATION COMPLETED"
    )
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()
