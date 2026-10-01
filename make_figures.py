"""
Figure generation for the CIC-Trap4Phish paper.

    python make_figures.py seeds        Figure 7  - F1 over ten seeds per model
    python make_figures.py centralized  Table 17/18 - centralized MLP, ten seeds
    python make_figures.py local        Table 18 - local-only models per client
    python make_figures.py tables       Table 13/14 - pooled results and McNemar
    python make_figures.py convergence  Figure 8  - test F1 after each round
    python make_figures.py sensitivity  Figure 9  - sensitivity to mu and to rounds
    python make_figures.py shap         Figure 11 - global SHAP importance per format
    python make_figures.py lime         Figure 12 - local explanations for two test files

`shap` and `lime` read the released FedProx checkpoint and the test split;
they train nothing and finish in a minute or two.

`seeds` (20 runs), `convergence` (2 long runs) and `sensitivity` (16 runs)
each train models and take hours. All three checkpoint after every run and
resume where they left off, and all three restore the released checkpoints
that training overwrites.

Figures are written to results/figures/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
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


def _flwr_env():
    """Environment for a `flwr run` subprocess."""

    import os

    scripts = PROJECT_ROOT / ".venv" / "Scripts"
    env = os.environ.copy()
    env["PATH"] = f"{scripts}{os.pathsep}{env.get('PATH', '')}"
    env["CIC_TRAP4PHISH_ROOT"] = str(PROJECT_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"

    exe = scripts / "flwr.exe"
    return (str(exe) if exe.exists() else "flwr"), env


def _protect(algorithm: str):
    """Back up the released checkpoint before a run overwrites it."""

    ckpt = (
        PROJECT_ROOT / "results" / f"mfl_{algorithm}"
        / f"mfl_{algorithm}_global_model.pt"
    )
    backup = ckpt.with_suffix(".sweep_backup")

    if ckpt.exists() and not backup.exists():
        backup.write_bytes(ckpt.read_bytes())

    return ckpt, backup


def _kill_stray_flower() -> None:
    """
    Leftover SuperLink / Ray processes make the next run stall waiting for
    a third SuperNode that never joins. Clear them between runs.
    """

    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process | Where-Object { $_.ProcessName -match 'flwr|flower' } "
         "| Stop-Process -Force -ErrorAction SilentlyContinue"],
        capture_output=True, text=True,
    )
    time.sleep(3)


def _train(algorithm: str, extra: str, timeout: int = 14400, attempts: int = 3):
    """Run one federated training; return the trained model."""

    ckpt, backup = _protect(algorithm)
    flwr, env = _flwr_env()

    mu = 0.1 if algorithm == "fedprox" else 0.0

    last = ""

    for attempt in range(1, attempts + 1):

        _kill_stray_flower()

        before = ckpt.stat().st_mtime if ckpt.exists() else 0

        proc = subprocess.run(
            [flwr, "run", ".", "--run-config",
             f"algorithm='{algorithm}' proximal-mu={mu} {extra}", "--stream"],
            cwd=PROJECT_ROOT / "fl-multimodal",
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
        )

        if ckpt.exists() and ckpt.stat().st_mtime != before:
            break

        last = (proc.stderr or proc.stdout or "")[-300:]
        print(f"    attempt {attempt}/{attempts} produced no checkpoint; "
              f"retrying", flush=True)

    else:
        raise RuntimeError(
            f"{algorithm} ({extra}): no checkpoint after {attempts} "
            f"attempts. Last output:\n{last}"
        )

    model = MultiModalMFLModel()
    model.load_state_dict(
        torch.load(ckpt, map_location="cpu", weights_only=True)
    )
    model.eval()

    if backup.exists():
        ckpt.write_bytes(backup.read_bytes())

    return model


def score_model(model) -> dict:
    """Pooled and per-format metrics on the shared test set."""

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    row, t, p = {}, [], []

    for modality in MODALITIES:
        X, y = get_global_test_data(modality)
        prob = predict_fn(model, modality)(X)
        pred = (prob >= 0.5).astype(int)
        row[modality] = float(f1_score(y, pred, zero_division=0))
        t.append(y)
        p.append(pred)

    true, pred = np.concatenate(t), np.concatenate(p)
    tn, fp, fn, tp = confusion_matrix(true, pred).ravel()

    row["pooled_f1"] = float(f1_score(true, pred, zero_division=0))
    row["pooled_accuracy"] = float(accuracy_score(true, pred))
    row["pooled_fpr"] = float(fp / (fp + tn))

    return row


# ==================================================================
# Figure 7 - distribution of F1 over ten seeds
# ==================================================================

SEEDS = tuple(range(10))
SEEDS_JSON = FIGURES / "figure7_seeds.json"


def figure_seeds(resume: bool = True) -> None:
    """Ten seeds per federated model, plus the tests the paper specifies."""

    print("Figure 7 - distribution of F1 over ten seeds per federated model")
    print(f"  {len(SEEDS)} seeds x 2 models = {len(SEEDS) * 2} training runs")

    FIGURES.mkdir(parents=True, exist_ok=True)

    done = {}
    if resume and SEEDS_JSON.exists():
        for r in json.loads(SEEDS_JSON.read_text(encoding="utf-8")):
            done[(r["model"], r["seed"])] = r
        print(f"  resuming: {len(done)} of {len(SEEDS) * 2} already complete")

    for algorithm in ("fedavg", "fedprox"):
        name = "MFL FedAvg" if algorithm == "fedavg" else "MFL FedProx"

        for seed in SEEDS:
            if (name, seed) in done:
                continue

            print(f"  {name} seed={seed} ...", flush=True)

            model = _train(algorithm, f"num-server-rounds=5 seed={seed} "
                                      f"measure-communication=false")

            r = {"model": name, "seed": seed, **score_model(model)}
            done[(name, seed)] = r

            SEEDS_JSON.write_text(
                json.dumps(list(done.values()), indent=2), encoding="utf-8"
            )
            print(f"    pooled F1={r['pooled_f1']:.4f} "
                  f"acc={r['pooled_accuracy']:.4f} Word={r['Word']:.4f}")

    _cleanup_backups()
    plot_seeds(list(done.values()))


def seed_statistics(rows: list[dict]) -> dict:
    """The tests Table 12 specifies for the seed-level comparison."""

    from scipy import stats

    a = [r for r in rows if r["model"] == "MFL FedAvg"]
    b = [r for r in rows if r["model"] == "MFL FedProx"]

    by_seed_a = {r["seed"]: r for r in a}
    by_seed_b = {r["seed"]: r for r in b}
    paired = sorted(set(by_seed_a) & set(by_seed_b))

    fa = np.array([by_seed_a[s]["pooled_f1"] for s in paired])
    fb = np.array([by_seed_b[s]["pooled_f1"] for s in paired])

    out = {"n_pairs": len(paired)}

    if len(paired) >= 2:
        out["paired_t_p"] = float(stats.ttest_rel(fb, fa).pvalue)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(fb, fa).pvalue)
        except ValueError:
            out["wilcoxon_p"] = None
        # Brown-Forsythe = Levene centred on the median.
        out["brown_forsythe_p"] = float(
            stats.levene(fa, fb, center="median").pvalue
        )

    for label, arr, src in (
        ("FedAvg", fa, a), ("FedProx", fb, b),
    ):
        acc = np.array([r["pooled_accuracy"] for r in src])
        fpr = np.array([r["pooled_fpr"] for r in src])
        out[label] = {
            "f1_mean": float(arr.mean()), "f1_sd": float(arr.std(ddof=1)),
            "f1_min": float(arr.min()), "f1_max": float(arr.max()),
            "acc_mean": float(acc.mean()), "acc_sd": float(acc.std(ddof=1)),
            "fpr_mean": float(fpr.mean()), "fpr_sd": float(fpr.std(ddof=1)),
        }

    return out


def plot_seeds(rows: list[dict]) -> None:

    models = ["MFL FedAvg", "MFL FedProx"]
    colors = {"MFL FedAvg": "#e08a3c", "MFL FedProx": "#1f5c85"}

    fig, (ax_box, ax_fmt) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # ---- left: pooled F1 distribution ----
    data = [
        [r["pooled_f1"] for r in rows if r["model"] == m] for m in models
    ]

    bp = ax_box.boxplot(
        data, widths=0.45, patch_artist=True, medianprops=dict(color="white",
        linewidth=1.6), showfliers=False,
    )
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.85)
        patch.set_edgecolor("none")

    for i, m in enumerate(models, start=1):
        pts = [r["pooled_f1"] for r in rows if r["model"] == m]
        jitter = (RNG.random(len(pts)) - 0.5) * 0.16
        ax_box.scatter(np.full(len(pts), i) + jitter, pts, s=26,
                       color="#222222", zorder=3, alpha=0.75)

    ax_box.set_xticks([1, 2])
    ax_box.set_xticklabels(models, fontsize=10)
    ax_box.set_ylabel("pooled F1", fontsize=9.5)
    ax_box.set_title(f"Pooled F1 over {len(data[0])} seeds", fontsize=11,
                     fontweight="600", pad=8)
    ax_box.yaxis.grid(True, color=C_GRID, linewidth=0.7)
    style(ax_box)

    # ---- right: per-format spread ----
    width = 0.36
    x = np.arange(len(MODALITIES))

    for i, m in enumerate(models):
        means = [np.mean([r[f] for r in rows if r["model"] == m])
                 for f in MODALITIES]
        sds = [np.std([r[f] for r in rows if r["model"] == m], ddof=1)
               for f in MODALITIES]
        ax_fmt.bar(x + (i - 0.5) * width, means, width * 0.92, yerr=sds,
                   capsize=3, label=m, color=colors[m],
                   edgecolor="white", linewidth=0.8,
                   error_kw=dict(ecolor="#444444", lw=1.1))

    ax_fmt.set_xticks(x)
    ax_fmt.set_xticklabels(MODALITIES, fontsize=10)
    ax_fmt.set_ylabel("F1 (mean +/- sd)", fontsize=9.5)
    ax_fmt.set_ylim(0, 1.08)
    ax_fmt.set_title("F1 per format", fontsize=11, fontweight="600", pad=8)
    ax_fmt.legend(frameon=False, fontsize=9, loc="lower left")
    ax_fmt.yaxis.grid(True, color=C_GRID, linewidth=0.7)
    style(ax_fmt)

    fig.suptitle(
        "Variability of the federated models across training seeds",
        fontsize=12.5, fontweight="600", y=1.02,
    )
    fig.tight_layout()
    save(fig, "figure7_seeds.png")

    stats_out = seed_statistics(rows)
    (FIGURES / "figure7_seeds_statistics.json").write_text(
        json.dumps(stats_out, indent=2), encoding="utf-8"
    )

    print()
    print("  TABLE 17 values")
    for m in ("FedAvg", "FedProx"):
        s = stats_out[m]
        print(f"    MFL {m:<8} acc {s['acc_mean']:.4f} +/- {s['acc_sd']:.4f}   "
              f"F1 {s['f1_mean']:.4f} +/- {s['f1_sd']:.4f}   "
              f"FPR {s['fpr_mean']:.4f} +/- {s['fpr_sd']:.4f}")
    print(f"    paired t (F1)      p = {stats_out.get('paired_t_p')}")
    print(f"    Wilcoxon (F1)      p = {stats_out.get('wilcoxon_p')}")
    print(f"    Brown-Forsythe     p = {stats_out.get('brown_forsythe_p')}")


# ==================================================================
# Table 17 / Table 18 - centralized MLP
# ==================================================================
#
# The paper (Section 6.2) defines it precisely:
#
#   "It uses exactly the encoders and classifier of Section 5 and trains
#    them on the union of the clients' local training sets, 50,745 files,
#    for ten epochs, the same number of passes over the data as five
#    rounds of two local epochs."
#
# The 50,745 figure matters. The full training portion is 63,433 files,
# but each client holds back 20% of its partition for validation, so the
# federated models only ever see 50,745. Training the MLP on the larger
# pool would hand it more data than the models it is meant to isolate,
# and the gap would no longer be the cost of federation alone.
#
# One detail the paper leaves open: it says the optimizer is "new per
# format", which in the client means a fresh Adam for each format each
# round. Centrally there are no rounds, so we use a single Adam over all
# parameters and interleave the four formats within every epoch. That
# keeps the shared classifier exposed to all formats throughout, which
# is the closest centralized analogue to what aggregation achieves.
# ==================================================================

MLP_EPOCHS = 10
MLP_BATCH = 64
MLP_LR = 0.001

CENTRALIZED_JSON = FIGURES / "table17_centralized_mlp.json"


def union_training_data():
    """The union of the clients' local training sets, scaled."""

    from sklearn.model_selection import train_test_split

    from cic_trap4phish_mfl.data import CLIENT_MODALITIES, build_client_data

    client_data = build_client_data()

    parts: dict[str, tuple[list, list]] = {m: ([], []) for m in MODALITIES}

    for client_id, modalities in CLIENT_MODALITIES.items():
        for modality in modalities:

            X, y = client_data[client_id][modality]

            # Same 20% validation holdout the client applies.
            X_train, _, y_train, _ = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )

            parts[modality][0].append(X_train)
            parts[modality][1].append(y_train)

    out, total = {}, 0

    for modality, (xs, ys) in parts.items():
        X = np.concatenate(xs)
        y = np.concatenate(ys)
        out[modality] = (
            scaler(modality).transform(X).astype(np.float32),
            y.astype(np.float32),
        )
        total += len(y)

    return out, total


def local_training_data(client_id: int):
    """One client's own local training set, scaled. No other client's data."""

    from sklearn.model_selection import train_test_split

    from cic_trap4phish_mfl.data import CLIENT_MODALITIES, build_client_data

    client_data = build_client_data()

    out, total = {}, 0

    for modality in CLIENT_MODALITIES[client_id]:

        X, y = client_data[client_id][modality]

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        out[modality] = (
            scaler(modality).transform(X_train).astype(np.float32),
            y_train.astype(np.float32),
        )
        total += len(y_train)

    return out, total


def _fit(data: dict, seed: int):
    """Train the MFL network on whatever formats `data` contains."""

    import random as _random

    from torch import nn

    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = MultiModalMFLModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    criterion = nn.BCEWithLogitsLoss()

    tensors = {
        m: (torch.tensor(X), torch.tensor(y).view(-1, 1))
        for m, (X, y) in data.items()
    }

    model.train()

    for _ in range(MLP_EPOCHS):

        # Build the full batch schedule for the epoch, then shuffle it so
        # the formats interleave rather than arriving in blocks.
        schedule = []
        for modality, (X, y) in tensors.items():
            order = torch.randperm(len(y))
            for start in range(0, len(y), MLP_BATCH):
                schedule.append((modality, order[start:start + MLP_BATCH]))

        _random.shuffle(schedule)

        for modality, index in schedule:
            X, y = tensors[modality]
            optimizer.zero_grad()
            logits = model.forward_single(modality, X[index])
            criterion(logits.view(-1, 1), y[index]).backward()
            optimizer.step()

    model.eval()
    return model


def train_centralized_mlp(seed: int):
    """Centralized MLP: the union of every client's local training set."""

    data, _ = union_training_data()
    return _fit(data, seed)


def score_subset(model, modalities) -> dict:
    """
    Score only the formats a model was actually trained on.

    A local-only client has no data for the formats it does not hold, so
    its encoders for those formats are untouched random weights. Scoring
    them would report noise, not a result; the paper marks those cells
    n/a. "Pooled" here therefore means pooled over the held formats only,
    not over all 15,860 test files.
    """

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    row, t, p = {}, [], []

    for modality in MODALITIES:
        if modality not in modalities:
            row[modality] = None
            continue

        X, y = get_global_test_data(modality)
        prob = predict_fn(model, modality)(X)
        pred = (prob >= 0.5).astype(int)
        row[modality] = float(f1_score(y, pred, zero_division=0))
        t.append(y)
        p.append(pred)

    true, pred = np.concatenate(t), np.concatenate(p)
    tn, fp, fn, tp = confusion_matrix(true, pred).ravel()

    row["pooled_f1"] = float(f1_score(true, pred, zero_division=0))
    row["pooled_accuracy"] = float(accuracy_score(true, pred))
    row["pooled_fpr"] = float(fp / (fp + tn))
    row["n_test"] = int(len(true))

    return row


# ==================================================================
# Table 13 / Table 14 - single-run pooled results and McNemar
# ==================================================================

TABLES_JSON = FIGURES / "table13_14.json"

BOOTSTRAP_RESAMPLES = 1000


def bootstrap_f1_ci(y_true, y_pred, resamples=BOOTSTRAP_RESAMPLES):
    """95% percentile CI for F1, resampling test files with replacement."""

    from sklearn.metrics import f1_score

    rng = np.random.default_rng(42)
    n = len(y_true)
    scores = []

    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))

    return (
        float(np.percentile(scores, 2.5)),
        float(np.percentile(scores, 97.5)),
    )


def full_metrics(y_true, y_pred, y_prob) -> dict:
    """Every column Table 13 asks for."""

    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score,
        precision_score, recall_score, roc_auc_score,
    )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    low, high = bootstrap_f1_ci(y_true, y_pred)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_ci_low": low,
        "f1_ci_high": high,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "fpr": float(fp / (fp + tn)),
        "fp": int(fp),
        "fn": int(fn),
    }


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    Exact binomial McNemar test on paired predictions.

    n_a: files only A gets right; n_b: files only B gets right.
    """

    from scipy import stats

    n_a = int(np.sum(correct_a & ~correct_b))
    n_b = int(np.sum(~correct_a & correct_b))
    n = n_a + n_b

    p = (
        float(stats.binomtest(n_a, n, 0.5).pvalue)
        if n > 0 else 1.0
    )

    return {"n_a": n_a, "n_b": n_b, "p": p, "n_discordant": n}


def tables_13_14(resume: bool = True) -> None:
    """Fill the Centralized MLP row of Table 13 and extend Table 14."""

    import pandas as pd

    print("Table 13 / Table 14")

    results = PROJECT_ROOT / "results"

    preds = {}
    for name, rel in (
        ("Random Forest", "random_forest/predictions/pooled.csv"),
        ("XGBoost", "xgboost/predictions/pooled.csv"),
        ("MFL FedAvg", "mfl_fedavg/predictions/pooled.csv"),
        ("MFL FedProx", "mfl_fedprox/predictions/pooled.csv"),
    ):
        preds[name] = pd.read_csv(results / rel)

    y_true = preds["Random Forest"].y_true.values
    modality = preds["Random Forest"].modality.values

    for name, df in preds.items():
        if not (df.y_true.values == y_true).all():
            raise RuntimeError(f"{name} predictions are not row-aligned")

    # ---- Centralized MLP, single run (seed 0) ----

    print("  training centralized MLP (seed 0) for the single-run row ...")

    model = train_centralized_mlp(0)

    mlp_pred, mlp_prob = [], []
    for m in MODALITIES:
        X, _ = get_global_test_data(m)
        prob = predict_fn(model, m)(X)
        mlp_prob.append(prob)
        mlp_pred.append((prob >= 0.5).astype(int))

    mlp = pd.DataFrame({
        "modality": modality,
        "y_true": y_true,
        "y_pred": np.concatenate(mlp_pred),
        "y_prob_malicious": np.concatenate(mlp_prob),
    })
    mlp.to_csv(results / "centralized_mlp_predictions.csv", index=False)
    preds["Centralized MLP"] = mlp

    # ---- Table 13 ----

    order = ["Random Forest", "XGBoost", "Centralized MLP",
             "MFL FedAvg", "MFL FedProx"]

    table13 = {}
    for name in order:
        df = preds[name]
        table13[name] = full_metrics(
            df.y_true.values, df.y_pred.values, df.y_prob_malicious.values
        )

    print()
    print("  TABLE 13 (single run per model)")
    print(f"    {'Model':<17}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}"
          f"{'[95% CI]':>20}{'AUC':>8}{'FPR':>8}{'FP':>7}{'FN':>7}")
    for name in order:
        r = table13[name]
        ci = f"[{r['f1_ci_low']:.4f}, {r['f1_ci_high']:.4f}]"
        mark = "  <-- new" if name == "Centralized MLP" else ""
        print(f"    {name:<17}{r['accuracy']:>8.4f}{r['precision']:>8.4f}"
              f"{r['recall']:>8.4f}{r['f1']:>8.4f}{ci:>20}"
              f"{r['roc_auc']:>8.4f}{r['fpr']*100:>7.2f}%"
              f"{r['fp']:>7,}{r['fn']:>7,}{mark}")

    # ---- Table 14 ----

    correct = {n: (df.y_pred.values == y_true) for n, df in preds.items()}

    pairs = [
        ("Random Forest", "XGBoost"),
        ("Random Forest", "MFL FedProx"),
        ("XGBoost", "MFL FedProx"),
        ("MFL FedProx", "MFL FedAvg"),
        # New pairings involving the centralized MLP.
        ("Random Forest", "Centralized MLP"),
        ("Centralized MLP", "MFL FedProx"),
        ("Centralized MLP", "MFL FedAvg"),
    ]

    table14 = []
    print()
    print("  TABLE 14 McNemar on the 15,860 test files")
    print(f"    {'Model A':<17}{'Model B':<17}{'n_A':>8}{'n_B':>8}{'p':>14}")

    for a, b in pairs:
        r = mcnemar(correct[a], correct[b])
        table14.append({"model_a": a, "model_b": b, **r})
        p = "< 1e-100" if r["p"] < 1e-100 else f"{r['p']:.3g}"
        mark = "  <-- new" if "Centralized MLP" in (a, b) else ""
        print(f"    {a:<17}{b:<17}{r['n_a']:>8,}{r['n_b']:>8,}{p:>14}{mark}")

    # ---- where the disagreements fall, by format ----

    print()
    print("  Where Random Forest is right and the model is wrong, by format")
    for name in ("Centralized MLP", "MFL FedProx"):
        only_rf = correct["Random Forest"] & ~correct[name]
        counts = {
            m: int(np.sum(only_rf & (modality == m))) for m in MODALITIES
        }
        print(f"    vs {name:<17} total {int(only_rf.sum()):>5,}  "
              + "  ".join(f"{m} {c:,}" for m, c in counts.items()))

    TABLES_JSON.write_text(
        json.dumps({"table13": table13, "table14": table14}, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"  wrote {TABLES_JSON.relative_to(PROJECT_ROOT)}")


LOCAL_JSON = FIGURES / "table18_local_only.json"


def table_local_only(resume: bool = True) -> None:
    """Each client trained alone on its own formats (Table 18)."""

    import statistics as st

    from cic_trap4phish_mfl.data import CLIENT_MODALITIES

    print("Local-only models - ten seeds per client (Table 18)")

    FIGURES.mkdir(parents=True, exist_ok=True)

    rows = []
    if resume and LOCAL_JSON.exists():
        rows = json.loads(LOCAL_JSON.read_text(encoding="utf-8"))
        print(f"  resuming: {len(rows)} runs already complete")

    done = {(r["client"], r["seed"]) for r in rows}

    for client_id in range(3):

        modalities = CLIENT_MODALITIES[client_id]
        data, total = local_training_data(client_id)

        print(f"  Client {client_id + 1} ({', '.join(modalities)}) - "
              f"{total:,} training files")

        for seed in SEEDS:
            if (client_id, seed) in done:
                continue

            model = _fit(data, seed)

            row = {
                "client": client_id,
                "paper_client": client_id + 1,
                "modalities": list(modalities),
                "seed": seed,
                "train_files": total,
                **score_subset(model, modalities),
            }
            rows.append(row)

            LOCAL_JSON.write_text(
                json.dumps(rows, indent=2), encoding="utf-8"
            )

        got = [r for r in rows if r["client"] == client_id]
        f1 = [r["pooled_f1"] for r in got]
        print(f"    pooled F1 {st.mean(f1):.4f} +/- {st.stdev(f1):.4f} "
              f"over {len(f1)} seeds")

    # ---- Table 18 rows ----

    print()
    print("  TABLE 18 - Local-only rows (mean over ten seeds)")
    print(f"    {'Model':<22} {'PDF':>8} {'HTML':>8} {'Word':>8} "
          f"{'Excel':>8} {'Pooled':>8}")

    for client_id in range(3):
        got = [r for r in rows if r["client"] == client_id]
        if not got:
            continue

        cells = []
        for m in MODALITIES:
            vals = [r[m] for r in got if r[m] is not None]
            cells.append(f"{st.mean(vals):.4f}" if vals else "n/a")

        pooled = st.mean([r["pooled_f1"] for r in got])

        print(f"    {'Local-only, Client ' + str(client_id + 1):<22} "
              + " ".join(f"{c:>8}" for c in cells)
              + f" {pooled:>8.4f}")

    # ---- does joining the federation help each client? ----

    print()
    print("  Does a client gain by joining? (FedProx vs local-only, per format)")

    fedprox = MultiModalMFLModel()
    fedprox.load_state_dict(
        torch.load(FEDPROX, map_location="cpu", weights_only=True)
    )
    fedprox.eval()
    fed_scores = score_model(fedprox)

    for client_id in range(3):
        got = [r for r in rows if r["client"] == client_id]
        if not got:
            continue
        for m in CLIENT_MODALITIES[client_id]:
            local = st.mean([r[m] for r in got if r[m] is not None])
            delta = fed_scores[m] - local
            verdict = "federation better" if delta > 0 else "local better"
            print(f"    Client {client_id + 1} {m:<6} local {local:.4f}  "
                  f"FedProx {fed_scores[m]:.4f}  "
                  f"diff {delta:+.4f}  {verdict}")


def table_centralized(resume: bool = True) -> None:
    """Ten seeds of the centralized MLP, for Table 17 and Table 18."""

    import statistics as st

    print("Centralized MLP - ten seeds (Table 17 / Table 18)")

    _, total = union_training_data()
    print(f"  training files (union of client train sets): {total:,}")
    if total != 50745:
        print(f"  NOTE: paper states 50,745; this split gives {total:,}")

    FIGURES.mkdir(parents=True, exist_ok=True)

    rows = []
    if resume and CENTRALIZED_JSON.exists():
        rows = json.loads(CENTRALIZED_JSON.read_text(encoding="utf-8"))
        print(f"  resuming: {len(rows)} of {len(SEEDS)} already complete")

    done = {r["seed"] for r in rows}

    for seed in SEEDS:
        if seed in done:
            continue

        print(f"  seed {seed} ...", flush=True)

        model = train_centralized_mlp(seed)
        row = {"model": "Centralized MLP", "seed": seed, **score_model(model)}
        rows.append(row)

        CENTRALIZED_JSON.write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
        print(f"    pooled F1={row['pooled_f1']:.4f} "
              f"acc={row['pooled_accuracy']:.4f}")

    f1 = [r["pooled_f1"] for r in rows]
    acc = [r["pooled_accuracy"] for r in rows]
    fpr = [r["pooled_fpr"] for r in rows]

    print()
    print("  TABLE 17 row")
    print(f"    Centralized MLP  acc {st.mean(acc):.4f} +/- {st.stdev(acc):.4f}"
          f"   F1 {st.mean(f1):.4f} +/- {st.stdev(f1):.4f}"
          f"   FPR {st.mean(fpr):.4f} +/- {st.stdev(fpr):.4f}")

    print()
    print("  TABLE 18 row (mean per-format F1)")
    per = {m: st.mean([r[m] for r in rows]) for m in MODALITIES}
    print("    Centralized MLP  " + "  ".join(
        f"{m} {per[m]:.4f}" for m in MODALITIES
    ) + f"  Pooled {st.mean(f1):.4f}")


# ==================================================================
# Figure 8 - convergence over communication rounds
# ==================================================================

CONVERGENCE_ROUNDS = 30


def figure_convergence(resume: bool = True) -> None:
    """Per-round test metrics for both federated models."""

    print("Figure 8 - convergence over communication rounds")
    print(f"  {CONVERGENCE_ROUNDS} rounds per model, test set scored each round")

    FIGURES.mkdir(parents=True, exist_ok=True)

    histories = {}

    for algorithm in ("fedavg", "fedprox"):
        name = "MFL FedAvg" if algorithm == "fedavg" else "MFL FedProx"
        path = FIGURES / f"convergence_{algorithm}.json"

        if resume and path.exists():
            histories[name] = json.loads(path.read_text(encoding="utf-8"))
            print(f"  {name}: reusing existing {path.name}")
            continue

        print(f"  training {name} for {CONVERGENCE_ROUNDS} rounds ...",
              flush=True)

        _train(algorithm,
               f"num-server-rounds={CONVERGENCE_ROUNDS} seed=0 "
               f"log-per-round=true measure-communication=false",
               timeout=21600)

        histories[name] = json.loads(path.read_text(encoding="utf-8"))

    _cleanup_backups()
    plot_convergence(histories)


def plot_convergence(histories: dict) -> None:

    colors = {"MFL FedAvg": "#e08a3c", "MFL FedProx": "#1f5c85"}

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9), sharex=True)

    panels = [("pooled_f1", "Pooled")] + [(m, m) for m in MODALITIES]

    for ax, (key, title) in zip(axes, panels):
        for name, hist in histories.items():
            rounds = [h["round"] for h in hist]
            vals = [h[key] for h in hist]
            ax.plot(rounds, vals, marker="o", markersize=3.4, linewidth=1.9,
                    color=colors[name], label=name)

        ax.set_title(title, fontsize=10.5, fontweight="600", pad=7)
        ax.set_xlabel("round", fontsize=9)
        ax.set_ylim(0.55, 1.03)
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.7)
        style(ax)

    axes[0].set_ylabel("test F1", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Test F1 after each communication round",
        fontsize=12.5, fontweight="600", y=1.04,
    )
    fig.tight_layout()
    save(fig, "figure8_convergence.png")


def _cleanup_backups() -> None:
    """Restore any released checkpoint a sweep left overwritten."""

    for algorithm in ("fedavg", "fedprox"):
        ckpt = (
            PROJECT_ROOT / "results" / f"mfl_{algorithm}"
            / f"mfl_{algorithm}_global_model.pt"
        )
        backup = ckpt.with_suffix(".sweep_backup")
        if backup.exists():
            ckpt.write_bytes(backup.read_bytes())
            backup.unlink()
            print(f"  restored released {algorithm} checkpoint")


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
        "figure",
        choices=["seeds", "centralized", "local", "tables", "convergence",
                 "sensitivity",
                 "shap", "lime", "all"],
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="ignore partial results and restart the sweep",
    )
    args = parser.parse_args()
    resume = not args.no_resume

    if args.figure in ("seeds", "all"):
        figure_seeds(resume=resume)
    if args.figure in ("centralized", "all"):
        table_centralized(resume=resume)
    if args.figure in ("local", "all"):
        table_local_only(resume=resume)
    if args.figure in ("tables", "all"):
        tables_13_14(resume=resume)
    if args.figure in ("convergence", "all"):
        figure_convergence(resume=resume)
    if args.figure in ("sensitivity", "all"):
        figure_sensitivity(resume=resume)
    if args.figure in ("shap", "all"):
        figure_shap()
    if args.figure in ("lime", "all"):
        figure_lime()


if __name__ == "__main__":
    main()
