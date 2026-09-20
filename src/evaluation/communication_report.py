"""
CIC-Trap4Phish — communication overhead report.

Consumes the per-message ledgers written by the instrumented Flower
server (`cic_trap4phish_mfl.server_app.CommunicationLedger`) and produces
the combined comparison table and graph.

Inputs (produced by `flwr run`):
    results/comparison/communication_fedavg_raw.csv
    results/comparison/communication_fedprox_raw.csv

Outputs:
    results/comparison/communication_overhead.csv
    results/comparison/communication_comparison.png

BYTE ACCOUNTING
---------------
Every figure here is measured from real Flower message payloads.

    Payload_Bytes   ArrayRecord.count_bytes() — the serialized record
                    including per-tensor dtype/shape metadata and keys.

    Wire_Bytes      len(ArrayRecord.deflate()) — the compressed form
                    actually transmitted.

Nothing is derived from parameter counts. The report prints the naive
`num_parameters x 4` estimate alongside the measured payload purely to
show how far off that estimate is.

If a run has not been executed, its rows are simply absent — no values
are invented.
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

COMPARISON = PROJECT_ROOT / "results" / "comparison"

RUNS = {
    "MFL FedAvg": COMPARISON / "communication_fedavg_raw.csv",
    "MFL FedProx": COMPARISON / "communication_fedprox_raw.csv",
}

MODEL_COLOR = {
    "MFL FedAvg": "#fdae6b",
    "MFL FedProx": "#e6550d",
}


def load_runs() -> pd.DataFrame:
    """Load whichever ledgers exist."""

    frames = []

    for model, path in RUNS.items():

        if not path.exists():
            print(f"  [MISSING] {model}: {path.name} not found — run not executed")
            continue

        df = pd.read_csv(path)
        df["Model"] = model
        frames.append(df)

        print(f"  [OK]      {model}: {len(df)} messages from {path.name}")

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def build_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Per model / round / client upload+download totals."""

    upload = (
        raw[raw.Direction == "client_to_server"]
        .groupby(["Model", "Round", "Client"], as_index=False)
        .agg(
            Upload_Bytes=("Payload_Bytes", "sum"),
            Upload_Wire_Bytes=("Wire_Bytes", "sum"),
        )
    )

    download = (
        raw[raw.Direction == "server_to_client"]
        .groupby(["Model", "Round", "Client"], as_index=False)
        .agg(
            Download_Bytes=("Payload_Bytes", "sum"),
            Download_Wire_Bytes=("Wire_Bytes", "sum"),
        )
    )

    table = upload.merge(
        download, on=["Model", "Round", "Client"], how="outer"
    ).fillna(0)

    for column in (
        "Upload_Bytes",
        "Download_Bytes",
        "Upload_Wire_Bytes",
        "Download_Wire_Bytes",
    ):
        table[column] = table[column].astype(int)

    table["Total_Bytes"] = table.Upload_Bytes + table.Download_Bytes
    table["Total_Wire_Bytes"] = (
        table.Upload_Wire_Bytes + table.Download_Wire_Bytes
    )

    return table.sort_values(["Model", "Round", "Client"]).reset_index(drop=True)


def naive_estimate() -> int:
    """The parameter-count estimate this measurement replaces."""

    from cic_trap4phish_mfl.model import MultiModalMFLModel

    model = MultiModalMFLModel()

    return int(sum(p.numel() for p in model.state_dict().values()) * 4)


def make_chart(table: pd.DataFrame) -> Path:
    """Two panels: total volume per model, and cumulative growth."""

    models = [m for m in RUNS if m in set(table.Model)]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)

    # ---- panel 1: totals, upload vs download ----

    totals = table.groupby("Model", as_index=False).agg(
        Upload=("Upload_Bytes", "sum"),
        Download=("Download_Bytes", "sum"),
    )
    totals = totals.set_index("Model").loc[models].reset_index()

    x = np.arange(len(models))
    width = 0.34

    up = (totals.Upload / 1024).tolist()
    down = (totals.Download / 1024).tolist()

    bars_up = ax_left.bar(
        x - width / 2, up, width, label="Upload (client → server)",
        color="#6baed6", edgecolor="white", linewidth=1,
    )
    bars_down = ax_left.bar(
        x + width / 2, down, width, label="Download (server → client)",
        color="#e6550d", edgecolor="white", linewidth=1,
    )

    for bars in (bars_up, bars_down):
        for bar in bars:
            ax_left.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(up + down) * 0.015,
                f"{bar.get_height():,.0f}",
                ha="center", va="bottom", fontsize=8.5, color="#333333",
            )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(models, fontsize=10)
    ax_left.set_ylabel("Total volume (KiB)", fontsize=10)
    ax_left.set_title(
        "Total communication volume (measured)",
        fontsize=11.5, fontweight="600", pad=10,
    )
    ax_left.legend(frameon=False, fontsize=8.5)

    # ---- panel 2: cumulative bytes per round ----

    # The two curves coincide exactly when FedProx costs the same as
    # FedAvg. Drawing the second dashed and wider keeps both visible
    # instead of one silently hiding the other.
    curves = {}

    for index, model in enumerate(models):
        sub = (
            table[table.Model == model]
            .groupby("Round", as_index=False)["Total_Bytes"]
            .sum()
            .sort_values("Round")
        )
        cumulative = sub.Total_Bytes.cumsum() / 1024
        curves[model] = cumulative.tolist()

        ax_right.plot(
            sub.Round,
            cumulative,
            marker="o" if index == 0 else "s",
            markersize=9 if index == 0 else 5,
            linewidth=4 if index == 0 else 2,
            linestyle="-" if index == 0 else "--",
            alpha=0.55 if index == 0 else 1.0,
            color=MODEL_COLOR[model],
            label=model,
        )

    identical = (
        len(curves) == 2
        and len(set(tuple(v) for v in curves.values())) == 1
    )

    if identical:
        ax_right.text(
            0.03, 0.94,
            "curves coincide exactly:\nidentical communication cost",
            transform=ax_right.transAxes,
            fontsize=8.5, color="#555555", va="top",
        )

    ax_right.set_xlabel("Server round", fontsize=10)
    ax_right.set_ylabel("Cumulative volume (KiB)", fontsize=10)
    ax_right.set_title(
        "Cumulative communication per round",
        fontsize=11.5, fontweight="600", pad=10,
    )
    ax_right.set_xticks(sorted(table.Round.unique()))
    ax_right.legend(frameon=False, fontsize=9)

    for ax in (ax_left, ax_right):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)

    fig.suptitle(
        "MFL communication overhead — FedAvg vs FedProx",
        fontsize=13, fontweight="600", y=1.02,
    )
    fig.tight_layout()

    path = COMPARISON / "communication_comparison.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return path


def main() -> None:

    COMPARISON.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 78)
    print("CIC-Trap4Phish — COMMUNICATION OVERHEAD REPORT")
    print("=" * 78)

    raw = load_runs()

    if raw.empty:
        print()
        print("No communication ledgers found. Run the federated experiments:")
        print("  cd fl-multimodal")
        print("  flwr run . --run-config \"algorithm='fedavg'\"")
        print("  flwr run . --run-config \"algorithm='fedprox' proximal-mu=0.1\"")
        print()
        print("No file written — communication overhead is NOT estimated.")
        return

    table = build_table(raw)

    output = COMPARISON / "communication_overhead.csv"
    table.to_csv(output, index=False)

    print()
    print("PER-ROUND / PER-CLIENT (bytes)")
    print("-" * 78)
    print(table.to_string(index=False))

    print()
    print("TOTALS")
    print("-" * 78)

    summary = table.groupby("Model", as_index=False).agg(
        Rounds=("Round", "nunique"),
        Clients=("Client", "nunique"),
        Upload_Bytes=("Upload_Bytes", "sum"),
        Download_Bytes=("Download_Bytes", "sum"),
        Total_Bytes=("Total_Bytes", "sum"),
        Total_Wire_Bytes=("Total_Wire_Bytes", "sum"),
    )

    for _, row in summary.iterrows():
        print(
            f"  {row.Model:12s} "
            f"rounds={row.Rounds}  clients={row.Clients}  "
            f"up={row.Upload_Bytes:,}B  down={row.Download_Bytes:,}B  "
            f"total={row.Total_Bytes:,}B  "
            f"wire={row.Total_Wire_Bytes:,}B"
        )

    # Show how wrong the parameter-count estimate would have been.
    estimate = naive_estimate()
    per_message = int(raw.Payload_Bytes.median())

    print()
    print("MEASURED vs NAIVE ESTIMATE (per model transfer)")
    print("-" * 78)
    print(f"  naive num_params x 4     : {estimate:,} B")
    print(f"  measured payload         : {per_message:,} B "
          f"({per_message / estimate:.2f}x the estimate)")
    print(f"  measured wire (deflated) : {int(raw.Wire_Bytes.median()):,} B")
    print("  The estimate captures neither serialization nor compression.")

    chart = make_chart(table)

    print()
    print("=" * 78)
    print("COMMUNICATION REPORT COMPLETE")
    print("=" * 78)
    print(f"  {output.relative_to(PROJECT_ROOT)}")
    print(f"  {chart.relative_to(PROJECT_ROOT)}")
    print()


if __name__ == "__main__":
    main()
