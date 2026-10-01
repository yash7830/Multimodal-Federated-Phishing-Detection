"""
CIC-Trap4Phish
Multimodal Federated Learning ServerApp.

Client modality availability:

    Client 0 -> PDF + HTML
    Client 1 -> HTML + Word
    Client 2 -> PDF + Excel

Aggregation:

    PDF encoder   -> PDF-capable clients only
    HTML encoder  -> HTML-capable clients only
    Word encoder  -> Word-capable clients only
    Excel encoder -> Excel-capable clients only
    Shared classifier -> all participating clients

FedAvg:
    proximal-mu = 0.0

FedProx:
    proximal-mu = 0.1

The client performs the FedProx proximal regularization.
The server performs the modality-aware aggregation.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
)

from flwr.serverapp import (
    Grid,
    ServerApp,
)

from flwr.serverapp.strategy import FedAvg


NUM_CLIENTS = 3
NUM_ROUNDS = 5

CLIENT_MODALITIES = {
    0: ("PDF", "HTML"),
    1: ("HTML", "Word"),
    2: ("PDF", "Excel"),
}


def parameter_block(name: str) -> str:
    """Return the modality block owning a model parameter."""

    if name.startswith("encoders.PDF."):
        return "PDF"

    if name.startswith("encoders.HTML."):
        return "HTML"

    if name.startswith("encoders.Word."):
        return "Word"

    if name.startswith("encoders.Excel."):
        return "Excel"

    if name.startswith("shared_classifier."):
        return "SHARED"

    return "UNKNOWN"


# ============================================================
# COMMUNICATION OVERHEAD MEASUREMENT
# ============================================================
#
# These figures are MEASURED from the actual Flower message payloads,
# not derived from parameter counts.
#
# For every ArrayRecord that crosses the boundary we record:
#
#   payload_bytes   ArrayRecord.count_bytes() — the serialized record,
#                   including per-tensor dtype/shape metadata and keys.
#
# Do NOT use len(ArrayRecord.deflate()) as a transmitted size. Despite the
# name, deflate() returns the record's index of array identifiers (a list
# of content hashes), not the compressed arrays:
#
#   >>> ArrayRecord(model.state_dict()).deflate()[:40]
#   b'ArrayRecord 8bd56599df0aa04bfc76262929e25df5...'
#
# Its length is therefore unrelated to what crosses the wire, and an
# earlier version of this file reported it as a "compressed" size. Only
# count_bytes() is reported now.
#
# A naive `num_parameters x 4` estimate is also wrong: it omits the
# serialization metadata, which is why the measurement exists at all.
# ============================================================


def record_size(arrays: ArrayRecord) -> int:
    """Measure one ArrayRecord: its serialized size in bytes."""

    return int(arrays.count_bytes())


class CommunicationLedger:
    """Accumulates per-round, per-client byte counts for one run."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.rows: list[dict] = []
        # node_id -> stable client index, assigned on first contact
        self._client_index: dict[int, int] = {}

    def client_label(self, node_id: int) -> str:
        if node_id not in self._client_index:
            self._client_index[node_id] = len(self._client_index)
        return f"client_{self._client_index[node_id]}"

    def add(
        self,
        server_round: int,
        client: str,
        direction: str,
        phase: str,
        payload_bytes: int,
    ) -> None:
        self.rows.append(
            {
                "Model": self.model_name,
                "Round": server_round,
                "Client": client,
                "Phase": phase,
                "Direction": direction,
                "Payload_Bytes": payload_bytes,
            }
        )

    def write(self, path: Path) -> None:
        """Write per-message rows plus a per-round/per-client summary."""

        path.parent.mkdir(parents=True, exist_ok=True)

        fields = [
            "Model",
            "Round",
            "Client",
            "Phase",
            "Direction",
            "Payload_Bytes",
        ]

        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)

        # Summary: one row per (round, client) with upload/download split.
        summary_path = path.with_name(
            path.stem.replace("_raw", "") + "_summary.csv"
        )

        buckets: dict[tuple[int, str], dict] = {}

        for row in self.rows:
            key = (row["Round"], row["Client"])
            bucket = buckets.setdefault(
                key,
                {
                    "Model": self.model_name,
                    "Round": row["Round"],
                    "Client": row["Client"],
                    "Upload_Bytes": 0,
                    "Download_Bytes": 0,
                },
            )

            if row["Direction"] == "client_to_server":
                bucket["Upload_Bytes"] += row["Payload_Bytes"]
            else:
                bucket["Download_Bytes"] += row["Payload_Bytes"]

        summary_fields = [
            "Model",
            "Round",
            "Client",
            "Upload_Bytes",
            "Download_Bytes",
            "Total_Bytes",
        ]

        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()

            for key in sorted(buckets):
                bucket = buckets[key]
                bucket["Total_Bytes"] = (
                    bucket["Upload_Bytes"] + bucket["Download_Bytes"]
                )
                writer.writerow(bucket)

        total = sum(r["Payload_Bytes"] for r in self.rows)

        print()
        print("=" * 80)
        print("COMMUNICATION OVERHEAD (measured)")
        print("=" * 80)
        print(f"Messages recorded    : {len(self.rows)}")
        print(f"Total payload bytes  : {total:,}")
        print(f"Raw rows             : {path}")
        print(f"Per-round summary    : {summary_path}")
        print("=" * 80)


class MultimodalFedAvg(FedAvg):
    """
    Modality-aware FedAvg.

    Each modality encoder is aggregated only from clients that
    actually possess and trained that modality.

    The shared classifier is aggregated from all clients.

    Also measures real communication volume in both directions.
    """

    def __init__(self, *args, ledger: CommunicationLedger | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ledger = ledger

    # --------------------------------------------------------
    # Server -> client (download)
    # --------------------------------------------------------

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ):

        messages = list(
            super().configure_train(
                server_round,
                arrays,
                config,
                grid,
            )
        )

        if self.ledger is not None:

            payload = record_size(arrays)

            for message in messages:

                self.ledger.add(
                    server_round=server_round,
                    client=self.ledger.client_label(
                        message.metadata.dst_node_id
                    ),
                    direction="server_to_client",
                    phase="train",
                    payload_bytes=payload,
                )

        return messages

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ):

        messages = list(
            super().configure_evaluate(
                server_round,
                arrays,
                config,
                grid,
            )
        )

        if self.ledger is not None:

            payload = record_size(arrays)

            for message in messages:

                self.ledger.add(
                    server_round=server_round,
                    client=self.ledger.client_label(
                        message.metadata.dst_node_id
                    ),
                    direction="server_to_client",
                    phase="evaluate",
                    payload_bytes=payload,
                )

        return messages

    # --------------------------------------------------------
    # Client -> server (upload)
    # --------------------------------------------------------

    def aggregate_train(
        self,
        server_round: int,
        replies: list[Message],
    ):

        replies = list(replies)

        if self.ledger is not None:

            for reply in replies:

                if reply.has_error():
                    continue

                if "arrays" not in reply.content:
                    continue

                payload = record_size(reply.content["arrays"])

                self.ledger.add(
                    server_round=server_round,
                    client=self.ledger.client_label(
                        reply.metadata.src_node_id
                    ),
                    direction="client_to_server",
                    phase="train",
                    payload_bytes=payload,
                )

        return self._aggregate_train_impl(
            server_round,
            replies,
        )

    def _aggregate_train_impl(
        self,
        server_round: int,
        replies: list[Message],
    ):

        valid_replies = [
            reply
            for reply in replies
            if not reply.has_error()
        ]

        if not valid_replies:

            print(
                "[MFL SERVER] "
                f"Round {server_round}: no valid client replies."
            )

            return None, None

        client_records = []

        for reply in valid_replies:

            arrays = reply.content["arrays"]

            metrics = reply.content["metrics"]

            state_dict = (
                arrays.to_torch_state_dict()
            )

            client_records.append(
                {
                    "state": state_dict,
                    "metrics": metrics,
                }
            )

        reference_state = (
            client_records[0]["state"]
        )

        aggregated_state = {}

        # ----------------------------------------------------
        # Block-wise aggregation
        # ----------------------------------------------------

        for parameter_name in reference_state.keys():

            block = parameter_block(
                parameter_name
            )

            weighted_parameters = []

            total_block_weight = 0

            for client in client_records:

                state = client["state"]

                metrics = client["metrics"]

                if block == "SHARED":

                    weight = int(
                        metrics.get(
                            "num-examples",
                            0,
                        )
                    )

                elif block in {
                    "PDF",
                    "HTML",
                    "Word",
                    "Excel",
                }:

                    active = int(
                        metrics.get(
                            f"active-{block}",
                            0,
                        )
                    )

                    if active == 0:

                        weight = 0

                    else:

                        weight = int(
                            metrics.get(
                                f"samples-{block}",
                                0,
                            )
                        )

                else:

                    weight = 0

                if weight <= 0:
                    continue

                weighted_parameters.append(
                    (
                        state[
                            parameter_name
                        ],
                        weight,
                    )
                )

                total_block_weight += weight

            # ------------------------------------------------
            # No client updated this block.
            # ------------------------------------------------

            if not weighted_parameters:

                aggregated_state[
                    parameter_name
                ] = (
                    reference_state[
                        parameter_name
                    ]
                    .detach()
                    .clone()
                )

                continue

            # ------------------------------------------------
            # Weighted average
            # ------------------------------------------------

            result = torch.zeros_like(
                weighted_parameters[0][0]
            )

            for tensor, weight in (
                weighted_parameters
            ):

                result += (
                    tensor
                    * (
                        weight
                        / total_block_weight
                    )
                )

            aggregated_state[
                parameter_name
            ] = result

        # ----------------------------------------------------
        # Aggregate loss
        # ----------------------------------------------------

        total_examples = sum(
            int(
                client["metrics"].get(
                    "num-examples",
                    0,
                )
            )
            for client in client_records
        )

        if total_examples > 0:

            weighted_loss = (
                sum(
                    float(
                        client["metrics"].get(
                            "train_loss",
                            0.0,
                        )
                    )
                    *
                    int(
                        client["metrics"].get(
                            "num-examples",
                            0,
                        )
                    )
                    for client in client_records
                )
                / total_examples
            )

        else:

            weighted_loss = 0.0

        # ----------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------

        print()
        print(
            f"[MFL SERVER] "
            f"Round {server_round} block aggregation:"
        )

        for modality in (
            "PDF",
            "HTML",
            "Word",
            "Excel",
        ):

            modality_weight = sum(
                int(
                    client["metrics"].get(
                        f"samples-{modality}",
                        0,
                    )
                )
                for client in client_records
            )

            print(
                f"    {modality}: "
                f"{modality_weight} samples"
            )

        print(
            f"    SHARED: "
            f"{total_examples} samples"
        )

        return (
            ArrayRecord(
                aggregated_state
            ),
            MetricRecord(
                {
                    "train_loss": float(
                        weighted_loss
                    ),
                    "num-examples": int(
                        total_examples
                    ),
                }
            ),
        )


def build_strategy(ledger: CommunicationLedger | None = None):
    """
    Server aggregation remains modality-aware.

    FedProx regularization is applied on the client side, so the
    server uses the same block-wise aggregation for both FedAvg
    and FedProx.
    """

    return MultimodalFedAvg(
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_train_nodes=3,
        min_evaluate_nodes=3,
        min_available_nodes=3,
        ledger=ledger,
    )


app = ServerApp()


@app.main()
def main(
    grid: Grid,
    context: Context,
):

    from .model import (
        MultiModalMFLModel,
    )

    algorithm = str(
        context.run_config.get(
            "algorithm",
            "fedavg",
        )
    ).lower()

    if algorithm not in {
        "fedavg",
        "fedprox",
    }:

        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )

    if algorithm == "fedprox":

        proximal_mu = float(
            context.run_config.get(
                "proximal-mu",
                0.1,
            )
        )

    else:

        proximal_mu = 0.0

    num_rounds = int(
        context.run_config.get(
            "num-server-rounds",
            NUM_ROUNDS,
        )
    )

    learning_rate = float(
        context.run_config.get(
            "learning-rate",
            0.001,
        )
    )

    local_epochs = int(
        context.run_config.get(
            "local-epochs",
            2,
        )
    )

    batch_size = int(
        context.run_config.get(
            "batch-size",
            64,
        )
    )

    measure_communication = bool(
        context.run_config.get(
            "measure-communication",
            True,
        )
    )

    # Seed of the run. -1 (the default) leaves weight initialization
    # unseeded, which reproduces the behaviour of the original runs.
    run_seed = int(
        context.run_config.get(
            "seed",
            -1,
        )
    )

    # Per-round test metrics, used for the convergence figure. Off by
    # default because it scores the full 15,860-file test set after every
    # round, which roughly doubles the cost of a short run.
    log_per_round = bool(
        context.run_config.get(
            "log-per-round",
            False,
        )
    )

    if run_seed >= 0:

        import random as _random

        import numpy as _np

        _random.seed(run_seed)
        _np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        torch.cuda.manual_seed_all(run_seed)

    model = MultiModalMFLModel()

    initial_arrays = ArrayRecord(
        model.state_dict()
    )

    display_name = (
        "MFL FedProx"
        if algorithm == "fedprox"
        else "MFL FedAvg"
    )

    ledger = (
        CommunicationLedger(display_name)
        if measure_communication
        else None
    )

    strategy = build_strategy(ledger)

    print()
    print(
        "=" * 80
    )

    print(
        "CIC-Trap4Phish — "
        "MULTIMODAL FEDERATED LEARNING"
    )

    print(
        "=" * 80
    )

    print(
        f"Algorithm            : "
        f"{algorithm.upper()}"
    )

    print(
        f"Clients              : "
        f"{NUM_CLIENTS}"
    )

    print(
        f"Rounds               : "
        f"{num_rounds}"
    )

    print(
        "Client 0             : PDF + HTML"
    )

    print(
        "Client 1             : HTML + Word"
    )

    print(
        "Client 2             : PDF + Excel"
    )

    print(
        "Aggregation          : "
        "modality-aware block-wise"
    )

    if algorithm == "fedprox":

        print(
            f"Proximal mu          : "
            f"{proximal_mu}"
        )

    else:

        print(
            "Proximal mu          : 0.0"
        )

    print(
        f"Local epochs         : "
        f"{local_epochs}"
    )

    print(
        f"Batch size           : "
        f"{batch_size}"
    )

    print(
        f"Learning rate        : "
        f"{learning_rate}"
    )

    print(
        "=" * 80
    )

    print()

    # --------------------------------------------------------
    # Per-round evaluation on the global test set (Figure 8)
    # --------------------------------------------------------

    round_history: list[dict] = []

    def evaluate_global(server_round: int, arrays: ArrayRecord):
        """Score the aggregated model on the held-out test set."""

        from sklearn.metrics import accuracy_score, f1_score

        from .data import get_global_test_data

        probe = MultiModalMFLModel()
        probe.load_state_dict(arrays.to_torch_state_dict())
        probe.eval()

        row = {"round": server_round}
        all_true, all_pred = [], []

        for modality in ("PDF", "HTML", "Word", "Excel"):

            X, y = get_global_test_data(modality)

            with torch.no_grad():
                logits = probe.forward_single(
                    modality,
                    torch.tensor(X, dtype=torch.float32),
                )
                prob = torch.sigmoid(logits).cpu().numpy().ravel()

            pred = (prob >= 0.5).astype(int)
            row[modality] = float(f1_score(y, pred, zero_division=0))

            all_true.append(y)
            all_pred.append(pred)

        import numpy as _np

        true = _np.concatenate(all_true)
        pred = _np.concatenate(all_pred)

        row["pooled_f1"] = float(f1_score(true, pred, zero_division=0))
        row["pooled_accuracy"] = float(accuracy_score(true, pred))

        round_history.append(row)

        print(
            f"[ROUND {server_round}] pooled F1={row['pooled_f1']:.4f} "
            f"PDF={row['PDF']:.4f} HTML={row['HTML']:.4f} "
            f"Word={row['Word']:.4f} Excel={row['Excel']:.4f}"
        )

        return MetricRecord(
            {
                "test_pooled_f1": row["pooled_f1"],
                "test_pooled_accuracy": row["pooled_accuracy"],
            }
        )

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord(
            {
                "learning-rate": learning_rate,
                "local-epochs": local_epochs,
                "batch-size": batch_size,
                "proximal-mu": proximal_mu,
                "seed": run_seed,
            }
        ),
        num_rounds=num_rounds,
        evaluate_fn=evaluate_global if log_per_round else None,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    # Resolved via the shared helper: `flwr run` stages this app into
    # ~/.flwr/apps/, so parents[2] would point at the staging directory.
    from .data import PROJECT_ROOT as project_root

    results_dir = (
        project_root
        / "results"
        / f"mfl_{algorithm}"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        results_dir
        / (
            f"mfl_{algorithm}"
            "_global_model.pt"
        )
    )

    torch.save(
        result.arrays.to_torch_state_dict(),
        output_path,
    )

    # --------------------------------------------------------
    # Per-round history (Figure 8)
    # --------------------------------------------------------

    if round_history:

        import json

        history_path = (
            project_root
            / "results"
            / "figures"
            / f"convergence_{algorithm}.json"
        )

        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(
            json.dumps(round_history, indent=2), encoding="utf-8"
        )

        print(f"Saved per-round test metrics:\n{history_path}")

    # --------------------------------------------------------
    # Communication overhead
    # --------------------------------------------------------

    if ledger is not None:

        ledger.write(
            project_root
            / "results"
            / "comparison"
            / f"communication_{algorithm}_raw.csv"
        )

    print()
    print(
        "=" * 80
    )

    print(
        f"MFL {algorithm.upper()} "
        "TRAINING COMPLETED"
    )

    print(
        "=" * 80
    )

    print(
        f"Saved global model:\n"
        f"{output_path}"
    )

    print(
        "=" * 80
    )

    print()