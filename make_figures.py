"""
Figure generation for the CIC-Trap4Phish paper.

    python make_figures.py shap         Figure 11 - global SHAP importance per format
    python make_figures.py lime         Figure 12 - local explanations for two test files
    python make_figures.py sensitivity  Figure 9  - sensitivity to mu and to rounds

`shap` and `lime` read the released FedProx checkpoint and the test split;
they train nothing. `sensitivity` runs a 4 x 4 sweep of federated trainings
and is the only expensive command here.

Figures are written to results/figures/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "fl-multimodal"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from cic_trap4phish_mfl.data import (  # noqa: E402
    DATASETS,
    get_global_test_data,
    global_split,
    scaler,
)
from cic_trap4phish_mfl.model import MultiModalMFLModel  # noqa: E402

MODALITIES = ("PDF", "HTML", "Word", "Excel")

FIGURES = PROJECT_ROOT / "results" / "figures"

FEDPROX = (
    PROJECT_ROOT / "results" / "mfl_fedprox" / "mfl_fedprox_global_model.pt"
)

# Colour scheme shared across all figures in the paper.
C_MAL = "#c1442a"   # pushes toward malicious
C_BEN = "#2f6f9f"   # pushes toward benign
C_GRID = "#e6e6e6"
C_TEXT = "#222222"

# How many test files each SHAP estimate is averaged over. The full test
# set is 3,860-4,000 files per format; KernelExplainer over all of them is
# unnecessary for a mean absolute value that has converged well before this.
SHAP_SAMPLE = 300
SHAP_BACKGROUND = 100

RNG = np.random.default_rng(42)


# ==================================================================
# shared helpers
# ==================================================================


def load_fedprox() -> MultiModalMFLModel:
    if not FEDPROX.exists():
        raise SystemExit(f"FedProx checkpoint not found: {FEDPROX}")

    model = MultiModalMFLModel()
    model.load_state_dict(
        torch.load(FEDPROX, map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def predict_fn(model: MultiModalMFLModel, modality: str):
    """Probability of the malicious class, as a numpy -> numpy function."""

    def f(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model.forward_single(
                modality, torch.tensor(np.asarray(x), dtype=torch.float32)
            )
            return torch.sigmoid(logits).cpu().numpy().ravel()

    return f


def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=C_TEXT, labelsize=8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.relative_to(PROJECT_ROOT)} (+ .pdf)")
    return path


# ==================================================================
# Figure 11 - global SHAP importance per format
# ==================================================================


def figure_shap() -> None:
    """Mean absolute SHAP value of the FedProx model, per format."""

    import shap

    print("Figure 11 - global SHAP importance per format")
    print(f"  model: {FEDPROX.name}")
    print(f"  {SHAP_SAMPLE} test files per format, {SHAP_BACKGROUND} background")

    model = load_fedprox()

    results = {}

    for modality in MODALITIES:

        X_test, _ = get_global_test_data(modality)
        X_train, _, _, _ = global_split(modality)

        background = scaler(modality).transform(
            X_train[RNG.choice(len(X_train), SHAP_BACKGROUND, replace=False)]
        ).astype(np.float32)

        n = min(SHAP_SAMPLE, len(X_test))
        sample = X_test[RNG.choice(len(X_test), n, replace=False)]

        explainer = shap.KernelExplainer(predict_fn(model, modality), background)
        values = explainer.shap_values(sample, silent=True)
        values = np.asarray(values).reshape(n, -1)

        mean_abs = np.abs(values).mean(axis=0)
        # Signed mean tells us which direction the feature usually pushes.
        mean_signed = values.mean(axis=0)

        results[modality] = {
            "features": DATASETS[modality]["features"],
            "mean_abs": mean_abs,
            "mean_signed": mean_signed,
            "n": n,
        }

        print(f"  {modality:6s} n={n:4d}  top: "
              f"{DATASETS[modality]['features'][int(np.argmax(mean_abs))]}")

    # ---- plot: one panel per format ----

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))

    for ax, modality in zip(axes, MODALITIES):

        r = results[modality]
        order = np.argsort(r["mean_abs"])          # ascending for barh
        names = [r["features"][i] for i in order]
        vals = r["mean_abs"][order]
        signs = r["mean_signed"][order]

        colors = [C_MAL if s > 0 else C_BEN for s in signs]

        ax.barh(range(len(vals)), vals, color=colors, height=0.68)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(names, fontsize=7.4)
        ax.set_xlabel("mean |SHAP value|", fontsize=8.5)
        ax.set_title(f"{modality}  (n={r['n']})", fontsize=10.5,
                     fontweight="600", pad=8)
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.7)
        style(ax)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_MAL),
        plt.Rectangle((0, 0), 1, 1, color=C_BEN),
    ]
    fig.legend(
        handles, ["usually raises malicious score", "usually lowers it"],
        loc="lower center", ncol=2, frameon=False, fontsize=9,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        "Global feature importance of the MFL FedProx model, per format",
        fontsize=12.5, fontweight="600", y=1.02,
    )
    fig.tight_layout()
    save(fig, "figure11_global_shap.png")

    # Machine-readable companion so the numbers can be quoted in the text.
    out = FIGURES / "figure11_global_shap.json"
    out.write_text(json.dumps(
        {m: {"features": r["features"],
             "mean_abs_shap": r["mean_abs"].tolist(),
             "mean_signed_shap": r["mean_signed"].tolist(),
             "n_files": r["n"]}
         for m, r in results.items()}, indent=2), encoding="utf-8")
    print(f"  wrote {out.relative_to(PROJECT_ROOT)}")


# ==================================================================
# Figure 12 - local explanations for two test files
# ==================================================================


def pick_files(model: MultiModalMFLModel):
    """
    The two files the paper asks for:

      A  the malicious PDF the model scores most confidently
      B  the benign HTML file it flags with the highest probability
         (its most common error)
    """

    X_pdf, y_pdf = get_global_test_data("PDF")
    p_pdf = predict_fn(model, "PDF")(X_pdf)
    mal = np.where(y_pdf == 1)[0]
    a = mal[int(np.argmax(p_pdf[mal]))]

    X_html, y_html = get_global_test_data("HTML")
    p_html = predict_fn(model, "HTML")(X_html)
    ben = np.where(y_html == 0)[0]
    b = ben[int(np.argmax(p_html[ben]))]

    return (
        ("PDF", X_pdf[a], float(p_pdf[a]), 1, int(a)),
        ("HTML", X_html[b], float(p_html[b]), 0, int(b)),
    )


def figure_lime() -> None:
    """SHAP and LIME side by side for the two files named in the paper."""

    import shap
    from lime.lime_tabular import LimeTabularExplainer

    print("Figure 12 - local explanations for two test files")

    model = load_fedprox()
    cases = pick_files(model)

    for modality, _, prob, label, idx in cases:
        kind = "malicious" if label == 1 else "benign"
        print(f"  {modality:5s} test index {idx:5d}  true={kind:9s} "
              f"p(malicious)={prob:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    for row, (modality, x, prob, label, idx) in enumerate(cases):

        features = DATASETS[modality]["features"]
        X_train, y_train, _, _ = global_split(modality)
        X_train_s = scaler(modality).transform(X_train).astype(np.float32)
        f = predict_fn(model, modality)

        # ---------------- SHAP (local) ----------------
        background = X_train_s[
            RNG.choice(len(X_train_s), SHAP_BACKGROUND, replace=False)
        ]
        explainer = shap.KernelExplainer(f, background)
        sv = np.asarray(
            explainer.shap_values(x.reshape(1, -1), silent=True)
        ).ravel()

        order = np.argsort(np.abs(sv))
        ax = axes[row, 0]
        ax.barh(
            range(len(sv)), sv[order],
            color=[C_MAL if v > 0 else C_BEN for v in sv[order]], height=0.68,
        )
        ax.set_yticks(range(len(sv)))
        ax.set_yticklabels([features[i] for i in order], fontsize=7.6)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set_xlabel("SHAP value (effect on malicious score)", fontsize=8.5)
        ax.set_title("SHAP", fontsize=10, fontweight="600", pad=7)
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.7)
        style(ax)

        # ---------------- LIME (local) ----------------
        lime_explainer = LimeTabularExplainer(
            X_train_s,
            feature_names=features,
            class_names=["benign", "malicious"],
            discretize_continuous=True,
            random_state=42,
        )

        exp = lime_explainer.explain_instance(
            x,
            lambda z: np.column_stack([1.0 - f(z), f(z)]),
            num_features=len(features),
            num_samples=1000,
        )

        pairs = exp.as_list()
        conds = [c for c, _ in pairs][::-1]
        weights = [w for _, w in pairs][::-1]

        ax = axes[row, 1]
        ax.barh(
            range(len(weights)), weights,
            color=[C_MAL if w > 0 else C_BEN for w in weights], height=0.68,
        )
        ax.set_yticks(range(len(weights)))
        ax.set_yticklabels(conds, fontsize=7.2)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set_xlabel("LIME weight", fontsize=8.5)
        ax.set_title("LIME", fontsize=10, fontweight="600", pad=7)
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.7)
        style(ax)

        truth = "malicious" if label == 1 else "benign"
        verdict = "malicious" if prob >= 0.5 else "benign"
        correct = "correct" if (prob >= 0.5) == (label == 1) else "FALSE POSITIVE"

        axes[row, 0].text(
            -0.42, 1.16,
            f"({chr(97 + row)})  {modality} test file #{idx} - true {truth}, "
            f"predicted {verdict}  [p={prob:.4f}, {correct}]",
            transform=axes[row, 0].transAxes, fontsize=10.5,
            fontweight="600", color=C_TEXT,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_MAL),
        plt.Rectangle((0, 0), 1, 1, color=C_BEN),
    ]
    fig.legend(
        handles, ["raises malicious score", "lowers it"],
        loc="lower center", ncol=2, frameon=False, fontsize=9,
        bbox_to_anchor=(0.5, -0.03),
    )

    fig.suptitle(
        "Local explanations of the MFL FedProx model for two test files",
        fontsize=12.5, fontweight="600", y=1.00,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "figure12_local_explanations.png")


# ==================================================================
# Figure 9 - sensitivity to mu and to the number of rounds
# ==================================================================

MU_GRID = (0.001, 0.01, 0.1, 1.0)
ROUND_GRID = (5, 10, 20, 30)

SWEEP_JSON = FIGURES / "figure9_sensitivity.json"


def run_one(mu: float, rounds: int) -> dict:
    """One federated training at (mu, rounds), then score the global model."""

    import pandas as pd
    from sklearn.metrics import f1_score

    fl_dir = PROJECT_ROOT / "fl-multimodal"
    checkpoint = (
        PROJECT_ROOT / "results" / "mfl_fedprox" / "mfl_fedprox_global_model.pt"
    )
    backup = checkpoint.with_suffix(".sweep_backup")

    # The server always writes to the canonical path; protect the released
    # checkpoint and restore it when the sweep finishes.
    if checkpoint.exists() and not backup.exists():
        backup.write_bytes(checkpoint.read_bytes())

    import os

    scripts = PROJECT_ROOT / ".venv" / "Scripts"
    flwr_exe = scripts / "flwr.exe"
    flwr = str(flwr_exe) if flwr_exe.exists() else "flwr"

    # flwr shells out to flower-superlink, so its directory must be on PATH.
    env = os.environ.copy()
    env["PATH"] = f"{scripts}{os.pathsep}{env.get('PATH', '')}"
    env["CIC_TRAP4PHISH_ROOT"] = str(PROJECT_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        flwr, "run", ".",
        "--run-config",
        f"algorithm='fedprox' proximal-mu={mu} num-server-rounds={rounds} "
        f"measure-communication=false",
        "--stream",
    ]

    before = checkpoint.stat().st_mtime if checkpoint.exists() else 0

    subprocess.run(
        cmd, cwd=fl_dir, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
        timeout=14400, env=env,
    )

    if not checkpoint.exists() or checkpoint.stat().st_mtime == before:
        raise RuntimeError(
            f"mu={mu} rounds={rounds}: training produced no new checkpoint"
        )

    model = MultiModalMFLModel()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    # Put the released checkpoint back immediately, so an interrupted sweep
    # never leaves a sweep model sitting at the published path.
    if backup.exists():
        checkpoint.write_bytes(backup.read_bytes())

    per_format, pooled_true, pooled_pred = {}, [], []

    for modality in MODALITIES:
        X, y = get_global_test_data(modality)
        p = predict_fn(model, modality)(X)
        pred = (p >= 0.5).astype(int)
        per_format[modality] = float(f1_score(y, pred, zero_division=0))
        pooled_true.append(y)
        pooled_pred.append(pred)

    pooled = float(
        f1_score(np.concatenate(pooled_true), np.concatenate(pooled_pred),
                 zero_division=0)
    )

    return {"mu": mu, "rounds": rounds, "pooled_f1": pooled, **per_format}


def figure_sensitivity(resume: bool = True) -> None:
    """4 x 4 sweep over mu and rounds. This trains 16 models."""

    print("Figure 9 - sensitivity to mu and to the number of rounds")
    print(f"  grid: mu={list(MU_GRID)} x rounds={list(ROUND_GRID)} "
          f"= {len(MU_GRID) * len(ROUND_GRID)} training runs")

    FIGURES.mkdir(parents=True, exist_ok=True)

    done = {}
    if resume and SWEEP_JSON.exists():
        for r in json.loads(SWEEP_JSON.read_text(encoding="utf-8")):
            done[(r["mu"], r["rounds"])] = r
        print(f"  resuming: {len(done)} of 16 already complete")

    for mu in MU_GRID:
        for rounds in ROUND_GRID:
            if (mu, rounds) in done:
                continue
            print(f"  running mu={mu} rounds={rounds} ...", flush=True)
            r = run_one(mu, rounds)
            done[(mu, rounds)] = r
            SWEEP_JSON.write_text(
                json.dumps(list(done.values()), indent=2), encoding="utf-8"
            )
            print(f"    pooled F1={r['pooled_f1']:.4f}  HTML F1={r['HTML']:.4f}")

    # Restore the released checkpoint that the sweep overwrote.
    checkpoint = (
        PROJECT_ROOT / "results" / "mfl_fedprox" / "mfl_fedprox_global_model.pt"
    )
    backup = checkpoint.with_suffix(".sweep_backup")
    if backup.exists():
        checkpoint.write_bytes(backup.read_bytes())
        backup.unlink()
        print("  restored the released FedProx checkpoint")

    rows = list(done.values())
    plot_sensitivity(rows)


def plot_sensitivity(rows: list[dict]) -> None:

    fig, (ax_p, ax_h) = plt.subplots(1, 2, figsize=(12, 4.6))

    shades = ["#cfe0ee", "#8fb8d8", "#4a88b5", "#1f5c85"]

    for ax, key, title in (
        (ax_p, "pooled_f1", "Pooled F1"),
        (ax_h, "HTML", "HTML F1"),
    ):
        for i, mu in enumerate(MU_GRID):
            pts = sorted(
                [r for r in rows if r["mu"] == mu], key=lambda r: r["rounds"]
            )
            if not pts:
                continue
            ax.plot(
                [p["rounds"] for p in pts], [p[key] for p in pts],
                marker="o", markersize=5, linewidth=2,
                color=shades[i], label=f"mu = {mu}",
            )

        ax.set_xlabel("communication rounds", fontsize=9.5)
        ax.set_ylabel(title, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="600", pad=8)
        ax.set_xticks(list(ROUND_GRID))
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.7)
        style(ax)

    ax_p.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Sensitivity of MFL FedProx to the proximal coefficient and to "
        "training length",
        fontsize=12.5, fontweight="600", y=1.02,
    )
    fig.tight_layout()
    save(fig, "figure9_sensitivity.png")


# ==================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figure", choices=["shap", "lime", "sensitivity", "all"]
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="sensitivity: ignore partial results and restart the sweep",
    )
    args = parser.parse_args()

    if args.figure in ("shap", "all"):
        figure_shap()
    if args.figure in ("lime", "all"):
        figure_lime()
    if args.figure in ("sensitivity", "all"):
        figure_sensitivity(resume=not args.no_resume)


if __name__ == "__main__":
    main()
