"""
Multimodal Federated Phishing Detection — Streamlit demonstration frontend.

Upload one PDF / HTML / DOCX / XLSX file. The app detects the modality,
extracts that modality's feature schema, runs the trained MFL FedProx
global model, and shows the prediction with SHAP, LIME, and a
plain-language XAI briefing (local glossary, or Google Gemini).

Run:

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
FL_ROOT = PROJECT_ROOT / "fl-multimodal"

if str(FL_ROOT) not in sys.path:
    sys.path.insert(0, str(FL_ROOT))

from final_inference.llm_explain import DEFAULT_GEMINI_MODEL, load_project_dotenv

load_project_dotenv()

st.set_page_config(
    page_title="Multimodal Federated Phishing Detection",
    page_icon="🛡️",
    layout="wide",
)

RISK_COLOR = {
    "LOW": "#2e7d32",
    "MODERATE": "#f9a825",
    "HIGH": "#ef6c00",
    "CRITICAL": "#c62828",
}

EXTENSIONS = ["pdf", "html", "htm", "docx", "xlsx"]


@st.cache_resource(show_spinner=False)
def load_detector():
    """Import the detector once and keep it warm across reruns."""

    from final_inference.final_detector import detect_file

    return detect_file


@st.cache_data(show_spinner=False)
def run_detection(file_bytes: bytes, suffix: str):
    """Run extraction + FedProx + SHAP/LIME once per uploaded file."""

    detect_file = load_detector()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(file_bytes)
        staged_path = Path(handle.name)

    try:
        return detect_file(staged_path, with_llm=False)
    finally:
        staged_path.unlink(missing_ok=True)


def bar_chart(labels, values, title, xlabel):
    """Horizontal contribution chart, red = malicious, blue = benign."""

    fig, ax = plt.subplots(figsize=(6.4, 0.46 * len(labels) + 1.4), dpi=160)

    colors = ["#c62828" if v > 0 else "#1565c0" for v in values]

    ax.barh(range(len(labels)), values, color=colors, height=0.62)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="600", pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


# ====================================================================
# Header
# ====================================================================

st.title("Multimodal Federated Phishing Detection")

st.caption(
    "Heterogeneous multimodal federated learning with modality-specific "
    "encoders and a shared classifier. Predictions come from the trained "
    "**MFL FedProx** global model."
)

with st.sidebar:

    st.header("About")

    st.markdown(
        """
**Model** — MFL FedProx (proposed), trained with Flower across three
simulated organizations holding different modality subsets:

| Client | Modalities |
|---|---|
| 0 | PDF + HTML |
| 1 | HTML + Word |
| 2 | PDF + Excel |

Each modality has its own encoder projecting into a shared 32-D latent
space; the classifier on top is federated across all clients.

**Feature schemas**

| Modality | Features |
|---|---|
| PDF | 10 |
| HTML | 13 |
| Word | 10 |
| Excel | 10 |

**Risk thresholds** — malicious probability

- `< 0.20` LOW
- `< 0.50` MODERATE
- `< 0.80` HIGH
- `>= 0.80` CRITICAL
"""
    )

    st.info(
        "The modality datasets are **not paired at sample level**. This "
        "system does not fuse four views of one document; each file is "
        "scored through its own modality encoder.",
        icon="ℹ️",
    )

    st.header("Plain-language XAI")

    st.caption(
        "A local glossary always translates SHAP and LIME. Optionally, "
        "Google Gemini rewrites that briefing. The classifier verdict is "
        "never sent back through the model as a new decision."
    )

    use_llm = st.checkbox(
        "Explain with Google Gemini",
        value=False,
        help="Off still produces a readable briefing from the feature glossary.",
    )

    llm_api_key = ""
    llm_model = ""

    if use_llm:
        llm_model = st.text_input(
            "Model",
            value=os.environ.get("XAI_LLM_MODEL") or DEFAULT_GEMINI_MODEL,
        )

        llm_api_key = st.text_input(
            "Gemini API key",
            type="password",
            value="",
            help=(
                "Session only. Prefer GEMINI_API_KEY in .env, the "
                "environment, or Streamlit secrets."
            ),
        )

        if not llm_api_key:
            try:
                secret_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get(
                    "GOOGLE_API_KEY"
                )
            except Exception:  # noqa: BLE001 - secrets.toml is optional
                secret_key = None
            llm_api_key = (
                secret_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or ""
            )
            if llm_api_key:
                st.caption(
                    "Using an API key from .env, the environment, or "
                    "Streamlit secrets."
                )
            else:
                st.warning("No API key yet — the local glossary will be used.")

        st.caption(
            "Privacy: only the file's name, its extracted feature values, "
            "and the SHAP/LIME results are sent to Gemini — never the "
            "file itself."
        )

# ====================================================================
# Upload
# ====================================================================

uploaded = st.file_uploader(
    "Upload a document to analyse",
    type=EXTENSIONS,
    help="Supported: PDF, HTML, DOCX, XLSX",
)

if uploaded is None:
    st.info("Upload a PDF, HTML, DOCX, or XLSX file to run detection.")
    st.stop()

suffix = Path(uploaded.name).suffix or ".bin"
file_bytes = bytes(uploaded.getbuffer())

try:
    with st.spinner("Extracting features, running MFL FedProx, explaining…"):
        result = run_detection(file_bytes, suffix)

    from final_inference.llm_explain import narrate_xai

    # Streamlit reruns this script on every widget click. Remember successful
    # briefings per (file, LLM on/off, model) so we don't call Gemini again
    # (and burn quota) each time. Failed calls are not stored, so they retry.
    briefing_store = st.session_state.setdefault("briefings", {})
    briefing_key = (
        hashlib.sha256(file_bytes).hexdigest(),
        bool(use_llm),
        llm_model or "",
    )

    if briefing_key in briefing_store:
        result["llm_explanation"] = briefing_store[briefing_key]
    else:
        with st.spinner("Writing the plain-language briefing…"):
            result["llm_explanation"] = narrate_xai(
                result,
                with_llm=use_llm,
                api_key=llm_api_key or None,
                model=llm_model or None,
            )
        if not result["llm_explanation"].get("error"):
            briefing_store[briefing_key] = result["llm_explanation"]

except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
    st.error(f"Detection failed: {type(exc).__name__}: {exc}")
    st.stop()

# ====================================================================
# Result
# ====================================================================

prediction = result["prediction"]
malicious_p = float(result["malicious_probability"])
normal_p = float(result["normal_probability"])
confidence = float(result["confidence"])
risk = result["risk_level"]

st.subheader("Detection result")

if prediction == "MALICIOUS":
    st.error(f"**{prediction}** — {uploaded.name}", icon="🚨")
else:
    st.success(f"**{prediction}** — {uploaded.name}", icon="✅")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Detected modality", result["modality"])
col2.metric("Malicious probability", f"{malicious_p:.2%}")
col3.metric("Normal probability", f"{normal_p:.2%}")
col4.metric("Confidence", f"{confidence:.2%}")

col5.markdown(
    f"""
<div style="font-size:0.8rem;color:#666;margin-bottom:0.25rem">Risk level</div>
<div style="font-size:1.5rem;font-weight:700;color:{RISK_COLOR.get(risk, '#333')}">
{risk}
</div>
""",
    unsafe_allow_html=True,
)

st.progress(
    min(max(malicious_p, 0.0), 1.0),
    text=f"Malicious probability {malicious_p:.2%}",
)

briefing = result.get("llm_explanation") or {}
if briefing.get("narrative"):
    source = briefing.get("source", "template")
    if source in ("llm", "gemini"):
        caption = f"Gemini briefing ({briefing.get('model') or 'chat model'})"
    else:
        caption = "Local glossary briefing (no LLM)"

    st.divider()
    st.subheader("Plain-language explanation")
    st.caption(caption)
    st.markdown(briefing["narrative"])
    if briefing.get("error"):
        st.info(briefing["error"])

# ====================================================================
# Explanations
# ====================================================================

st.divider()
st.subheader("Explanations")

st.caption(
    "Both explainers score the same feature vector. Red bars push the "
    "prediction toward MALICIOUS, blue bars toward NORMAL."
)

shap_tab, lime_tab, features_tab = st.tabs(
    ["SHAP", "LIME", "Extracted features"]
)

with shap_tab:

    shap_features = result.get("shap", {}).get("features", [])

    if not shap_features:
        st.warning("No SHAP explanation was produced for this file.")
    else:
        top = shap_features[:10]
        labels = [f["feature"] for f in top]
        values = [f["shap_value"] for f in top]

        left, right = st.columns([3, 2])

        with left:
            st.pyplot(
                bar_chart(
                    labels,
                    values,
                    "SHAP feature contributions",
                    "SHAP value (impact on malicious score)",
                ),
                use_container_width=True,
            )

        with right:
            st.markdown("**Top contributing features**")
            st.dataframe(
                [
                    {
                        "Feature": f["feature"],
                        "Value": round(f["value"], 4),
                        "SHAP": round(f["shap_value"], 4),
                        "Pushes toward": (
                            "MALICIOUS"
                            if f["direction"] == "SUPPORTS_MALICIOUS"
                            else "NORMAL"
                        ),
                    }
                    for f in top
                ],
                hide_index=True,
                use_container_width=True,
            )

        base = result["shap"].get("base_value")
        if base is not None:
            st.caption(
                f"Base value (average model output over the background "
                f"sample): {base:.4f}. SHAP values are additive shifts "
                f"from this baseline."
            )

with lime_tab:

    lime_features = result.get("lime", {}).get("features", [])

    if not lime_features:
        st.warning("No LIME explanation was produced for this file.")
    else:
        top = lime_features[:10]
        labels = [f.get("feature") or f.get("condition", "?") for f in top]
        values = [f["weight"] for f in top]

        left, right = st.columns([3, 2])

        with left:
            st.pyplot(
                bar_chart(
                    labels,
                    values,
                    "LIME local feature weights",
                    "LIME weight",
                ),
                use_container_width=True,
            )

        with right:
            st.markdown("**Local decision rules**")
            st.dataframe(
                [
                    {
                        "Condition": f.get("condition", ""),
                        "Weight": round(f["weight"], 4),
                        "Pushes toward": (
                            "MALICIOUS"
                            if f["direction"] == "SUPPORTS_MALICIOUS"
                            else "NORMAL"
                        ),
                    }
                    for f in top
                ],
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            "LIME fits a local surrogate around this single sample, so its "
            "rules describe the neighbourhood of this file only."
        )

with features_tab:

    st.markdown(
        f"**{result['feature_count']} features** extracted using the "
        f"{result['modality']} schema."
    )

    st.dataframe(
        [
            {"Feature": name, "Value": value}
            for name, value in result["features"].items()
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Deployment extractors implement the same feature schema the model "
        "was trained on. They are not the dataset authors' original "
        "extraction pipeline, so values may differ slightly from the "
        "released CSV features."
    )