"""
CIC-Trap4Phish
Unified XAI module.

Provides:
    - SHAP explanations
    - LIME explanations

for:
    PDF
    HTML
    Word
    Excel

The model is the trained global MFL FedProx model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import shap
import torch

from lime.lime_tabular import LimeTabularExplainer

_FL_ROOT = Path(__file__).resolve().parent.parent
if str(_FL_ROOT) not in sys.path:
    sys.path.insert(0, str(_FL_ROOT))

from cic_trap4phish_mfl.data import (
    PROJECT_ROOT,
    global_split,
    scaler,
)

from cic_trap4phish_mfl.model import (
    MultiModalMFLModel,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "mfl_fedprox"
    / "mfl_fedprox_global_model.pt"
)

SHAP_BACKGROUND_SIZE = 100
SHAP_MAX_EVALS = 200

LIME_BACKGROUND_SIZE = 500
LIME_NUM_SAMPLES = 1000
LIME_NUM_FEATURES = 10


FEATURES = {
    "PDF": [
        "text_length",
        "total_filters",
        "title_chars",
        "file_size",
        "object_count",
        "stream_count",
        "endstream_count",
        "metadata_size",
        "valid_pdf_header",
        "entropy_of_streams",
    ],

    "HTML": [
        "url_punct_char_count",
        "tag_count",
        "whitespace_ratio",
        "entropy",
        "form_count",
        "embedded_js_count",
        "html_whitespace_ratio",
        "script_entropy",
        "min_link_length",
        "external_link_count",
        "total_script_characters",
        "internal_link_count",
        "url_digit_count",
    ],

    "Word": [
        "ole_object_count",
        "ole_object_type_count",
        "macro_present",
        "dde_present",
        "vba_keywords_count",
        "entropy",
        "struct_ContentType",
        "struct_PartName",
        "file_size",
        "struct_pos",
    ],

    "Excel": [
        "entropy_of_text",
        "macro_chr_count",
        "macro_vocab_size",
        "macro_arithmetic_operator_count",
        "macro_token_count",
        "macro_max_line_length",
        "remote_template_present",
        "numeric_cell_count",
        "string_cell_count",
        "avg_cell_length",
    ],
}


# ============================================================
# MODEL
# ============================================================

def load_model() -> MultiModalMFLModel:
    """Load the trained global MFL FedProx model."""

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"FedProx global model not found:\n"
            f"{MODEL_PATH}"
        )

    model = MultiModalMFLModel()

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


# ============================================================
# BACKGROUND DATA
# ============================================================

def get_background_data(
    modality: str,
    sample_count: int,
) -> np.ndarray:
    """
    Use ONLY the global training split as the explanation
    background/distribution.
    """

    X_train, _, _, _ = (
        global_split(
            modality
        )
    )

    X_train = np.asarray(
        X_train,
        dtype=np.float32,
    )

    if len(X_train) <= sample_count:

        return X_train

    rng = np.random.default_rng(
        42
    )

    indices = rng.choice(
        len(X_train),
        size=sample_count,
        replace=False,
    )

    return X_train[
        indices
    ]


# ============================================================
# MODEL PROBABILITY WRAPPER
# ============================================================

def predict_malicious_probability(
    model: MultiModalMFLModel,
    modality: str,
    X_original: np.ndarray,
) -> np.ndarray:
    """
    Convert original-scale feature vectors into malicious
    probabilities using the same train-fitted scaler used
    during model training.
    """

    X_original = np.asarray(
        X_original,
        dtype=np.float32,
    )

    if X_original.ndim == 1:

        X_original = X_original.reshape(
            1,
            -1,
        )

    expected_features = len(
        FEATURES[
            modality
        ]
    )

    if X_original.shape[1] != expected_features:

        raise ValueError(
            f"{modality} expects "
            f"{expected_features} features, "
            f"received {X_original.shape[1]}"
        )

    modality_scaler = scaler(
        modality
    )

    X_scaled = (
        modality_scaler
        .transform(
            X_original
        )
        .astype(
            np.float32
        )
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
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
            .cpu()
            .numpy()
        )

    return probabilities


# ============================================================
# SHAP
# ============================================================

def explain_shap(
    model: MultiModalMFLModel,
    modality: str,
    sample: np.ndarray,
    background_size: int = SHAP_BACKGROUND_SIZE,
    max_evals: int = SHAP_MAX_EVALS,
) -> dict:
    """
    Generate a SHAP explanation for one sample.

    Positive SHAP values push toward MALICIOUS.
    Negative SHAP values push toward NORMAL.
    """

    sample = np.asarray(
        sample,
        dtype=np.float32,
    )

    if sample.ndim == 1:

        sample = sample.reshape(
            1,
            -1,
        )

    expected_features = len(
        FEATURES[
            modality
        ]
    )

    if sample.shape != (
        1,
        expected_features,
    ):

        raise ValueError(
            f"{modality} sample must have shape "
            f"(1, {expected_features}), "
            f"got {sample.shape}"
        )

    background = (
        get_background_data(
            modality,
            background_size,
        )
    )

    def prediction_function(
        X: np.ndarray,
    ) -> np.ndarray:

        return predict_malicious_probability(
            model,
            modality,
            X,
        )

    masker = shap.maskers.Independent(
        background
    )

    explainer = shap.Explainer(
        prediction_function,
        masker,
        algorithm="permutation",
    )

    shap_result = explainer(
        sample,
        max_evals=max_evals,
    )

    shap_values = np.asarray(
        shap_result.values
    )

    if shap_values.ndim == 3:

        shap_values = (
            shap_values[0, :, 0]
        )

    elif shap_values.ndim == 2:

        shap_values = (
            shap_values[0]
        )

    elif shap_values.ndim != 1:

        raise RuntimeError(
            f"Unexpected SHAP output shape: "
            f"{shap_values.shape}"
        )

    feature_names = FEATURES[
        modality
    ]

    ranked_indices = np.argsort(
        np.abs(
            shap_values
        )
    )[::-1]

    ranked = []

    for index in ranked_indices:

        shap_value = float(
            shap_values[index]
        )

        ranked.append(
            {
                "feature":
                    feature_names[index],

                "value":
                    float(
                        sample[
                            0,
                            index,
                        ]
                    ),

                "shap_value":
                    shap_value,

                "direction":
                    (
                        "SUPPORTS_MALICIOUS"
                        if shap_value > 0
                        else "SUPPORTS_NORMAL"
                    ),
            }
        )

    return {
        "base_value":
            float(
                np.asarray(
                    shap_result.base_values
                ).reshape(-1)[0]
            ),

        "features":
            ranked,

        "top_features":
            ranked[:5],
    }


# ============================================================
# LIME
# ============================================================

def explain_lime(
    model: MultiModalMFLModel,
    modality: str,
    sample: np.ndarray,
    background_size: int = LIME_BACKGROUND_SIZE,
    num_features: int = LIME_NUM_FEATURES,
    num_samples: int = LIME_NUM_SAMPLES,
) -> dict:
    """
    Generate a LIME local explanation.

    Positive weight:
        supports MALICIOUS

    Negative weight:
        supports NORMAL
    """

    sample = np.asarray(
        sample,
        dtype=np.float32,
    )

    if sample.ndim == 1:

        sample = sample.reshape(
            1,
            -1,
        )

    expected_features = len(
        FEATURES[
            modality
        ]
    )

    if sample.shape != (
        1,
        expected_features,
    ):

        raise ValueError(
            f"{modality} sample must have shape "
            f"(1, {expected_features}), "
            f"got {sample.shape}"
        )

    background = (
        get_background_data(
            modality,
            background_size,
        )
    )

    feature_names = FEATURES[
        modality
    ]

    def predict_proba(
        X: np.ndarray,
    ) -> np.ndarray:

        malicious = (
            predict_malicious_probability(
                model,
                modality,
                X,
            )
        )

        normal = (
            1.0
            - malicious
        )

        return np.column_stack(
            [
                normal,
                malicious,
            ]
        )

    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        class_names=[
            "NORMAL",
            "MALICIOUS",
        ],
        mode="classification",
        discretize_continuous=True,
        discretizer="quartile",
        random_state=42,
    )

    explanation = (
        explainer.explain_instance(
            sample[0],
            predict_proba,
            labels=(0, 1),
            num_features=min(
                num_features,
                expected_features,
            ),
            num_samples=num_samples,
        )
    )

    lime_pairs = (
        explanation.as_list(
            label=1
        )
    )

    ranked = []

    sorted_feature_names = sorted(
        feature_names,
        key=len,
        reverse=True,
    )

    for condition, weight in (
        lime_pairs
    ):

        matched_feature = None

        for feature_name in (
            sorted_feature_names
        ):

            if feature_name in condition:

                matched_feature = (
                    feature_name
                )

                break

        ranked.append(
            {
                "condition":
                    condition,

                "feature":
                    matched_feature,

                "weight":
                    float(weight),

                "direction":
                    (
                        "SUPPORTS_MALICIOUS"
                        if weight > 0
                        else "SUPPORTS_NORMAL"
                    ),
            }
        )

    return {
        "features":
            ranked,

        "top_features":
            ranked[:5],
    }


# ============================================================
# COMPLETE XAI
# ============================================================

def explain(
    model: MultiModalMFLModel,
    modality: str,
    sample: np.ndarray,
) -> dict:
    """
    Run both SHAP and LIME for one input.
    """

    shap_result = explain_shap(
        model,
        modality,
        sample,
    )

    lime_result = explain_lime(
        model,
        modality,
        sample,
    )

    return {
        "shap": shap_result,
        "lime": lime_result,
    }
