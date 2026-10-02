"""
CIC-Trap4Phish
FINAL DIRECT-FILE MFL FEDPROX DETECTOR

Pipeline:

    PDF / HTML / DOCX / XLSX
                ↓
       feature_extractors.py
                ↓
        train-fitted scaler
                ↓
        MFL FedProx model
                ↓
        NORMAL / MALICIOUS
                ↓
          Risk level
                ↓
            SHAP + LIME
                ↓
     Plain-language briefing
     (local glossary, or Gemini with --llm)

This is the final direct-file inference wrapper.

IMPORTANT
---------
The trained model uses the precomputed CIC-Trap4Phish feature
representations. The direct-file extractors implement the same
feature schema for deployment, but the original raw-file
feature-generation scripts were not available in this project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_FL_ROOT = Path(__file__).resolve().parent.parent
if str(_FL_ROOT) not in sys.path:
    sys.path.insert(0, str(_FL_ROOT))

from cic_trap4phish_mfl.data import scaler
from cic_trap4phish_mfl.model import MultiModalMFLModel

from final_inference.feature_extractors import (
    FEATURES,
    extract_feature_dictionary,
    extract_feature_vector,
)

from final_inference.xai import (
    explain,
)

from final_inference.llm_explain import (
    narrate_xai,
)

# ============================================================
# CONFIGURATION
# ============================================================

from cic_trap4phish_mfl.data import PROJECT_ROOT

# Load GEMINI_API_KEY (and friends) from the project's .env file, if present.
# Existing environment variables are never overridden.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "mfl_fedprox"
    / "mfl_fedprox_global_model.pt"
)


# ============================================================
# RISK CLASSIFICATION
# ============================================================

def calculate_risk_level(
    malicious_probability: float,
) -> str:
    """
    Convert malicious probability into an operational risk level.

    < 0.20  -> LOW
    < 0.50  -> MODERATE
    < 0.80  -> HIGH
    >= 0.80 -> CRITICAL
    """

    if malicious_probability < 0.20:
        return "LOW"

    if malicious_probability < 0.50:
        return "MODERATE"

    if malicious_probability < 0.80:
        return "HIGH"

    return "CRITICAL"


# ============================================================
# MODEL LOADING
# ============================================================

def load_model() -> MultiModalMFLModel:
    """
    Load the trained global MFL FedProx model.
    """

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "FedProx global model not found:\n"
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
# PREDICTION
# ============================================================

def predict_features(
    model: MultiModalMFLModel,
    modality: str,
    feature_vector: np.ndarray,
) -> float:
    """
    Predict malicious probability from an original-scale
    feature vector.
    """

    feature_vector = np.asarray(
        feature_vector,
        dtype=np.float32,
    )

    if feature_vector.ndim == 1:

        feature_vector = (
            feature_vector.reshape(
                1,
                -1,
            )
        )

    expected_features = len(
        FEATURES[
            modality
        ]
    )

    if feature_vector.shape != (
        1,
        expected_features,
    ):

        raise ValueError(
            f"{modality} requires shape "
            f"(1, {expected_features}), "
            f"received {feature_vector.shape}"
        )

    # --------------------------------------------------------
    # Apply EXACT training-fitted scaler.
    # --------------------------------------------------------

    modality_scaler = scaler(
        modality
    )

    scaled = (
        modality_scaler
        .transform(
            feature_vector
        )
        .astype(
            np.float32
        )
    )

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():

        logits = (
            model.forward_single(
                modality,
                tensor,
            )
        )

        probability = float(
            torch.sigmoid(
                logits
            )[0]
            .cpu()
            .item()
        )

    return probability


# ============================================================
# FINAL DIRECT-FILE DETECTION
# ============================================================

def detect_file(
    file_path: Path,
    with_llm: bool = False,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
) -> dict[str, Any]:
    """
    Complete direct-file detection pipeline.

    Steps:

        1. Detect format.
        2. Extract required features.
        3. Load global FedProx model.
        4. Generate prediction.
        5. Generate SHAP explanation.
        6. Generate LIME explanation.
        7. Assign risk level.
        8. Narrate SHAP/LIME in plain language
           (local glossary, or Gemini when with_llm=True).

    Notes
    -----
    llm_api_key : Gemini API key. Falls back to GEMINI_API_KEY /
                  GOOGLE_API_KEY from the environment or .env.
    llm_model   : Gemini model name (default: XAI_LLM_MODEL or
                  gemini-3.5-flash).
    llm_base_url: Deprecated and ignored. Kept only so existing callers
                  (e.g. app.py) that still pass it do not break.
    """

    file_path = (
        Path(file_path)
        .expanduser()
        .resolve()
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found:\n{file_path}"
        )

    print(
        f"[INFERENCE] File: {file_path}"
    )

    # --------------------------------------------------------
    # Feature extraction
    # --------------------------------------------------------

    modality, feature_vector = (
        extract_feature_vector(
            file_path
        )
    )

    print(
        f"[INFERENCE] Modality: {modality}"
    )

    print(
        f"[INFERENCE] Features extracted: "
        f"{len(feature_vector)}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    malicious_probability = (
        predict_features(
            model,
            modality,
            feature_vector,
        )
    )

    if malicious_probability >= 0.5:

        prediction = "MALICIOUS"

        confidence = (
            malicious_probability
        )

    else:

        prediction = "NORMAL"

        confidence = (
            1.0
            - malicious_probability
        )

    risk = calculate_risk_level(
        malicious_probability
    )

    # --------------------------------------------------------
    # SHAP + LIME
    # --------------------------------------------------------

    print(
        "[XAI] Generating SHAP explanation..."
    )

    xai_result = explain(
        model,
        modality,
        feature_vector,
    )

    shap_result = xai_result["shap"]

    print(
        "[XAI] Generating LIME explanation..."
    )

    lime_result = xai_result["lime"]

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    feature_dict = {
        name: float(value)
        for name, value
        in zip(
            FEATURES[
                modality
            ],
            feature_vector,
        )
    }

    briefing_input = {
        "file": str(file_path),
        "modality": modality,
        "prediction": prediction,
        "malicious_probability": malicious_probability,
        "normal_probability": 1.0 - malicious_probability,
        "confidence": float(confidence),
        "risk_level": risk,
        "shap": shap_result,
        "lime": lime_result,
    }

    print(
        "[XAI] Writing plain-language explanation..."
    )

    # base_url is intentionally NOT forwarded: the Gemini SDK has no use for it.
    llm_result = narrate_xai(
        briefing_input,
        with_llm=with_llm,
        api_key=llm_api_key,
        model=llm_model,
    )

    return {

        "file":
            str(file_path),

        "modality":
            modality,

        "model":
            "CIC-Trap4Phish MFL FedProx",

        "prediction":
            prediction,

        "malicious_probability":
            malicious_probability,

        "normal_probability":
            1.0
            - malicious_probability,

        "confidence":
            float(confidence),

        "risk_level":
            risk,

        "feature_count":
            len(feature_vector),

        "features":
            feature_dict,

        "shap":
            shap_result,

        "lime":
            lime_result,

        "llm_explanation":
            llm_result,
    }


# ============================================================
# CONSOLE OUTPUT
# ============================================================

def print_result(
    result: dict[str, Any],
) -> None:

    print()
    print("=" * 90)

    print(
        "CIC-Trap4Phish — "
        "FINAL DIRECT-FILE MFL FEDPROX DETECTOR"
    )

    print("=" * 90)

    print(
        f"File       : "
        f"{result['file']}"
    )

    print(
        f"Format     : "
        f"{result['modality']}"
    )

    print(
        f"Prediction : "
        f"{result['prediction']}"
    )

    print(
        f"Malicious probability : "
        f"{result['malicious_probability']:.4%}"
    )

    print(
        f"Normal probability    : "
        f"{result['normal_probability']:.4%}"
    )

    print(
        f"Confidence : "
        f"{result['confidence']:.4%}"
    )

    print(
        f"Risk level : "
        f"{result['risk_level']}"
    )

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    print()
    print("=" * 90)

    print(
        "SHAP — TOP CONTRIBUTING FEATURES"
    )

    print("=" * 90)

    for rank, item in enumerate(
        result["shap"]["top_features"],
        start=1,
    ):

        direction = (
            "SUPPORTS MALICIOUS"
            if item["shap_value"] > 0
            else "SUPPORTS NORMAL"
        )

        print(
            f"{rank:2}. "
            f"{item['feature']:<38} "
            f"value={item['value']:<14.4f} "
            f"SHAP={item['shap_value']:+.6f} "
            f"{direction}"
        )

    # --------------------------------------------------------
    # LIME
    # --------------------------------------------------------

    print()
    print("=" * 90)

    print(
        "LIME — LOCAL EXPLANATION"
    )

    print("=" * 90)

    for rank, item in enumerate(
        result["lime"]["top_features"],
        start=1,
    ):

        print(
            f"{rank:2}. "
            f"{item['condition']:<60} "
            f"weight={item['weight']:+.6f}"
        )

    briefing = result.get("llm_explanation") or {}
    narrative = briefing.get("narrative")

    if narrative:
        print()
        print("=" * 90)
        source = briefing.get("source", "template")
        model_name = briefing.get("model")
        title = "PLAIN-LANGUAGE EXPLANATION"
        if source in ("llm", "gemini") and model_name:
            title += f"  (Gemini: {model_name})"
        else:
            title += "  (local glossary)"
        print(title)
        print("=" * 90)
        print(narrative)
        if briefing.get("error"):
            print()
            print(f"[NOTE] {briefing['error']}")

    print("=" * 90)


# ============================================================
# JSON
# ============================================================

def save_result_json(
    result: dict[str, Any],
    output_path: Path,
) -> None:

    output_path = (
        output_path
        .expanduser()
        .resolve()
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )

    print(
        f"[SAVED] {output_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Direct-file CIC-Trap4Phish "
            "MFL FedProx detector with "
            "SHAP, LIME, and a plain-language "
            "XAI briefing."
        )
    )

    parser.add_argument(
        "file",
        type=str,
        help=(
            "PDF, HTML, HTM, DOCX, or XLSX file."
        ),
    )

    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help=(
            "Optional output JSON path."
        ),
    )

    parser.add_argument(
        "--llm",
        action="store_true",
        help=(
            "Narrate SHAP/LIME with Google Gemini. "
            "Requires GEMINI_API_KEY (or GOOGLE_API_KEY) in the "
            "environment or .env. Without a key the local "
            "glossary is used."
        ),
    )

    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help=(
            "Gemini model name. "
            "Default: XAI_LLM_MODEL or gemini-3.5-flash."
        ),
    )

    args = parser.parse_args()

    try:

        result = detect_file(
            Path(
                args.file
            ),
            with_llm=args.llm,
            llm_model=args.llm_model,
        )

        print_result(
            result
        )

        if args.json_output:

            save_result_json(
                result,
                Path(
                    args.json_output
                ),
            )

    except Exception as exc:

        print(
            f"\nERROR: {exc}",
            file=sys.stderr,
        )

        raise SystemExit(
            1
        )


if __name__ == "__main__":

    main()