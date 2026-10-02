"""
End-to-end smoke tests for the CIC-Trap4Phish final project.

Verifies the environment, the datasets, the four final models, the result
files, direct-file inference on all four modalities, and the plain-language
XAI layer (local glossary + optional Gemini).

Run from anywhere with the project venv active:

    python docs/smoke_test.py

Optional live Gemini check (needs GEMINI_API_KEY in .env or the environment):

    RUN_LIVE_LLM=1 python docs/smoke_test.py

Exits non-zero if any check fails.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Remember real keys (used only by the optional live test), then blank them so
# the default run is fully offline and always uses the local glossary.
# Empty string rather than pop(): load_dotenv() will not override a variable
# that already exists in the environment.
_REAL_KEYS = {v: os.environ.get(v, "") for v in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
for _v in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
    os.environ[_v] = ""

ROOT = Path(__file__).resolve().parents[1]
FL = ROOT / "fl-multimodal"

sys.path.insert(0, str(FL))

print("PYTHON", sys.executable)
print("ROOT  ", ROOT)
print()

errors: list[tuple[str, Exception]] = []


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except Exception as exc:  # noqa: BLE001 - reported, then summarised
        errors.append((name, exc))
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}")


# Shared fixture for the XAI narration tests.
FAKE_XAI = {
    "file": "sample.html",
    "modality": "HTML",
    "prediction": "MALICIOUS",
    "malicious_probability": 0.91,
    "normal_probability": 0.09,
    "confidence": 0.91,
    "risk_level": "CRITICAL",
    "shap": {
        "base_value": 0.4,
        "features": [
            {
                "feature": "form_count",
                "value": 2.0,
                "shap_value": 0.22,
                "direction": "SUPPORTS_MALICIOUS",
            },
            {
                "feature": "embedded_js_count",
                "value": 5.0,
                "shap_value": 0.11,
                "direction": "SUPPORTS_MALICIOUS",
            },
            {
                "feature": "internal_link_count",
                "value": 8.0,
                "shap_value": -0.04,
                "direction": "SUPPORTS_NORMAL",
            },
        ],
    },
    "lime": {
        "features": [
            {
                "feature": "form_count",
                "condition": "form_count > 1.00",
                "weight": 0.18,
                "direction": "SUPPORTS_MALICIOUS",
            },
            {
                "feature": "script_entropy",
                "condition": "script_entropy > 4.43",
                "weight": -0.05,
                "direction": "SUPPORTS_NORMAL",
            },
        ],
    },
}


# ------------------------------------------------------------------
# 1. Environment
# ------------------------------------------------------------------


def test_imports():
    import flwr
    import lime  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import shap  # noqa: F401
    import sklearn  # noqa: F401
    import torch
    import xgboost
    import pymupdf  # noqa: F401
    from bs4 import BeautifulSoup  # noqa: F401

    from cic_trap4phish_mfl.client_app import app as client_app
    from cic_trap4phish_mfl.data import DATASETS  # noqa: F401
    from cic_trap4phish_mfl.model import MultiModalMFLModel  # noqa: F401
    from cic_trap4phish_mfl.server_app import app as server_app
    from final_inference.feature_extractors import FEATURES  # noqa: F401
    from final_inference.final_detector import (  # noqa: F401
        calculate_risk_level,
        load_model,
    )

    assert client_app is not None
    assert server_app is not None

    print(
        f"      flwr {flwr.__version__} | torch {torch.__version__} "
        f"| xgboost {xgboost.__version__}"
    )


def test_streamlit_app_present():
    app = ROOT / "app.py"
    if not app.exists():
        raise FileNotFoundError(app)

    import ast

    ast.parse(app.read_text(encoding="utf-8"))
    print("      app.py parses")


def test_gemini_sdk_installed():
    """The Gemini SDK must be importable (replaces the old Groq client)."""

    from google import genai  # noqa: F401
    from google.genai import types  # noqa: F401

    print("      google-genai importable")


# ------------------------------------------------------------------
# 2. Data
# ------------------------------------------------------------------


def test_datasets():
    from cic_trap4phish_mfl.data import DATASETS

    expected_features = {"PDF": 10, "HTML": 13, "Word": 10, "Excel": 10}

    for modality, config in DATASETS.items():
        path = config["path"]

        if not path.exists():
            raise FileNotFoundError(path)

        count = len(config["features"])
        if count != expected_features[modality]:
            raise AssertionError(
                f"{modality}: expected {expected_features[modality]} "
                f"features, found {count}"
            )

        print(f"      {modality:6s} {count:2d} features  {path.name}")


def test_split_sizes():
    """All four models must score the same 15,860 test samples."""

    from cic_trap4phish_mfl.data import get_global_test_data

    total = 0
    for modality in ("PDF", "HTML", "Word", "Excel"):
        X_test, y_test = get_global_test_data(modality)
        total += len(y_test)

    if total != 15860:
        raise AssertionError(f"pooled test set is {total}, expected 15860")

    print(f"      pooled test samples: {total}")


# ------------------------------------------------------------------
# 3. Trained models
# ------------------------------------------------------------------


def test_models_on_disk():
    required = [
        ROOT / "results" / "mfl_fedavg" / "mfl_fedavg_global_model.pt",
        ROOT / "results" / "mfl_fedprox" / "mfl_fedprox_global_model.pt",
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    baselines = 0
    for family in ("random_forest", "xgboost"):
        model_dir = ROOT / "results" / family / "model"
        found = sorted(model_dir.glob("*.joblib")) if model_dir.is_dir() else []
        if len(found) != 4:
            raise AssertionError(
                f"{family}: expected 4 per-modality models, found {len(found)}"
            )
        baselines += len(found)

    print(f"      2 MFL checkpoints + {baselines} baseline models")


def test_fedprox_forward():
    import torch

    from cic_trap4phish_mfl.data import get_global_test_data
    from cic_trap4phish_mfl.model import MultiModalMFLModel
    from final_inference.final_detector import MODEL_PATH

    model = MultiModalMFLModel()
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    X, y = get_global_test_data("PDF")

    with torch.no_grad():
        logits = model.forward_single(
            "PDF", torch.tensor(X[:8], dtype=torch.float32)
        )
        probs = torch.sigmoid(logits).cpu().numpy().ravel()

    if not ((probs >= 0.0).all() and (probs <= 1.0).all()):
        raise AssertionError("probabilities outside [0, 1]")

    print(f"      PDF batch probs in range, labels {y[:8].astype(int).tolist()}")


# ------------------------------------------------------------------
# 4. Results
# ------------------------------------------------------------------


def test_comparison_files():
    import pandas as pd

    comparison = ROOT / "results" / "comparison" / "model_comparison.csv"

    if not comparison.exists():
        raise FileNotFoundError(comparison)

    df = pd.read_csv(comparison)

    expected = ["Random Forest", "XGBoost", "MFL FedAvg", "MFL FedProx"]

    if df.Model.tolist() != expected:
        raise AssertionError(f"model order is {df.Model.tolist()}")

    for column in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC"):
        if column not in df.columns:
            raise AssertionError(f"missing column {column}")

    missing = df[df[["Accuracy", "F1", "ROC_AUC"]].isna().any(axis=1)]
    if not missing.empty:
        print(f"      NOTE: not evaluated: {missing.Model.tolist()}")

    print(f"      {len(df)} models, correct ordering")


def test_graphs():
    required = [
        "accuracy_comparison.png",
        "precision_comparison.png",
        "recall_comparison.png",
        "f1_comparison.png",
        "roc_auc_comparison.png",
        "overall_comparison.png",
        "communication_comparison.png",
        "confusion_matrices.png",
    ]

    comparison = ROOT / "results" / "comparison"

    for name in required:
        path = comparison / name
        if not path.exists():
            raise FileNotFoundError(path)
        if path.stat().st_size < 5000:
            raise AssertionError(f"{name} is suspiciously small")

    print(f"      {len(required)} comparison graphs present")


def test_communication():
    import pandas as pd

    path = ROOT / "results" / "comparison" / "communication_overhead.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    for column in ("Model", "Round", "Client", "Upload_Bytes", "Download_Bytes"):
        if column not in df.columns:
            raise AssertionError(f"missing column {column}")

    if (df.Upload_Bytes <= 0).any() or (df.Download_Bytes <= 0).any():
        raise AssertionError("non-positive byte counts")

    totals = df.groupby("Model").Total_Bytes.sum()

    print(f"      {len(df)} rows; totals: {totals.to_dict()}")


# ------------------------------------------------------------------
# 5. Direct-file inference
# ------------------------------------------------------------------


def test_direct_file_inference():
    """Modality detection + extraction + prediction + SHAP + LIME."""

    sys.path.insert(0, str(ROOT / "docs"))

    from make_test_files import make_docx, make_html, make_pdf, make_xlsx

    from final_inference.final_detector import detect_file

    tmp = Path(tempfile.mkdtemp())

    cases = [
        ("sample.html", make_html, "HTML", 13),
        ("sample.docx", make_docx, "Word", 10),
        ("sample.xlsx", make_xlsx, "Excel", 10),
    ]

    pdf_path = tmp / "sample.pdf"
    if make_pdf(pdf_path):
        cases.append(("sample.pdf", None, "PDF", 10))

    for filename, builder, expected_modality, expected_features in cases:

        path = tmp / filename
        if builder is not None:
            builder(path)

        result = detect_file(path)

        if result["modality"] != expected_modality:
            raise AssertionError(
                f"{filename}: detected {result['modality']}, "
                f"expected {expected_modality}"
            )

        if result["feature_count"] != expected_features:
            raise AssertionError(
                f"{filename}: {result['feature_count']} features, "
                f"expected {expected_features}"
            )

        if result["prediction"] not in {"NORMAL", "MALICIOUS"}:
            raise AssertionError(f"{filename}: bad prediction")

        if result["risk_level"] not in {"LOW", "MODERATE", "HIGH", "CRITICAL"}:
            raise AssertionError(f"{filename}: bad risk level")

        probability_sum = (
            result["malicious_probability"] + result["normal_probability"]
        )
        if abs(probability_sum - 1.0) > 1e-6:
            raise AssertionError(f"{filename}: probabilities sum to {probability_sum}")

        if not result.get("shap", {}).get("features"):
            raise AssertionError(f"{filename}: no SHAP explanation")

        if not result.get("lime", {}).get("features"):
            raise AssertionError(f"{filename}: no LIME explanation")

        briefing = result.get("llm_explanation") or {}
        if not briefing.get("narrative"):
            raise AssertionError(f"{filename}: no plain-language briefing")
        # API keys are blanked at the top of this file, so the briefing
        # must come from the local glossary even if the app defaults to LLM.
        if briefing.get("source") != "template":
            raise AssertionError(
                f"{filename}: smoke test expected local glossary, "
                f"got source={briefing.get('source')}"
            )

        print(
            f"      {expected_modality:6s} {result['prediction']:9s} "
            f"p={result['malicious_probability']:.4f} "
            f"risk={result['risk_level']:8s} SHAP+LIME+glossary ok"
        )

    print(
        "      NOTE: synthetic fixtures are structurally minimal and fall "
        "outside the training distribution; they verify the pipeline, "
        "not detection accuracy."
    )


# ------------------------------------------------------------------
# 6. Plain-language XAI layer (glossary + Gemini)
# ------------------------------------------------------------------


def test_llm_glossary():
    """Local XAI narration must run without a network or API key."""

    from final_inference.llm_explain import narrate_xai

    briefing = narrate_xai(FAKE_XAI, with_llm=False)

    if briefing["source"] != "template":
        raise AssertionError(briefing["source"])
    if "malicious" not in briefing["narrative"].lower():
        raise AssertionError("briefing omitted the verdict")
    if "form_count" not in briefing["narrative"]:
        raise AssertionError("briefing omitted SHAP features")

    print("      glossary briefing mentions verdict + form_count")


def test_llm_falls_back_without_key():
    """With no key, with_llm=True must degrade to the glossary, not crash."""

    from final_inference.llm_explain import narrate_xai

    briefing = narrate_xai(FAKE_XAI, with_llm=True)

    if briefing["source"] != "template":
        raise AssertionError(
            f"expected template fallback, got source={briefing['source']}"
        )
    if not briefing.get("narrative"):
        raise AssertionError("fallback produced an empty narrative")

    print("      no key -> glossary fallback ok")


def test_llm_gemini_live():
    """Optional real Gemini call. Needs RUN_LIVE_LLM=1 and a key."""

    if os.environ.get("RUN_LIVE_LLM") != "1" or not any(_REAL_KEYS.values()):
        print("      SKIPPED (set RUN_LIVE_LLM=1 and GEMINI_API_KEY to run)")
        return

    # Restore the real keys that were blanked at import time.
    os.environ.update({k: v for k, v in _REAL_KEYS.items() if v})

    from final_inference.llm_explain import narrate_xai

    briefing = narrate_xai(FAKE_XAI, with_llm=True)

    # final_detector.print_result treats source == "llm" as an LLM briefing.
    if briefing["source"] not in ("llm", "gemini"):
        raise AssertionError(f"expected llm, got source={briefing['source']}")
    narrative = briefing["narrative"].lower()
    if "form_count" not in narrative and "form count" not in narrative:
        raise AssertionError("Gemini briefing omitted the top SHAP feature")

    print("      live Gemini briefing ok")


# ------------------------------------------------------------------

if __name__ == "__main__":

    check("environment imports", test_imports)
    check("streamlit app present", test_streamlit_app_present)
    check("gemini sdk installed", test_gemini_sdk_installed)
    check("dataset paths + feature schemas", test_datasets)
    check("shared test split (15,860)", test_split_sizes)
    check("trained models on disk", test_models_on_disk)
    check("FedProx forward pass", test_fedprox_forward)
    check("model_comparison.csv", test_comparison_files)
    check("comparison graphs", test_graphs)
    check("communication overhead", test_communication)
    check("direct-file inference (4 modalities)", test_direct_file_inference)
    check("plain-language XAI glossary", test_llm_glossary)
    check("LLM falls back without key", test_llm_falls_back_without_key)
    check("live Gemini briefing (optional)", test_llm_gemini_live)

    print()

    if errors:
        print(f"FAILED {len(errors)} of 14")
        for name, exc in errors:
            print(f"  {name}: {exc}")
        sys.exit(1)

    print("ALL CHECKS PASSED")