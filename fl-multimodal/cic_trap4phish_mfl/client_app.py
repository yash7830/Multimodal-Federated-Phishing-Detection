"""
CIC-Trap4Phish
Multimodal Federated Learning ClientApp.

Organization modality availability:

    Client 0 -> PDF + HTML
    Client 1 -> HTML + Word
    Client 2 -> PDF + Excel

Each modality has its own encoder:

    PDF   : 10 -> 32
    HTML  : 13 -> 32
    Word  : 10 -> 32
    Excel : 10 -> 32

All encoders map into the same 32-dimensional latent space.

FedAvg:
    proximal_mu = 0.0

FedProx:
    proximal_mu > 0.0

IMPORTANT:
    Flower MetricRecord accepts only:
        int
        float
        list[int]
        list[float]

    Therefore, all metrics returned by this client are numeric.
    Modality availability is represented using numeric flags:

        active-PDF   = 0/1
        active-HTML  = 0/1
        active-Word  = 0/1
        active-Excel = 0/1

The server uses those values for modality-aware block aggregation.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from sklearn.model_selection import train_test_split

from torch import nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)

from flwr.clientapp import ClientApp

from .data import (
    CLIENT_MODALITIES,
    build_client_data,
    scaler,
)

from .model import (
    MultiModalMFLModel,
)


# ============================================================
# APPLICATION IDENTIFIER
# ============================================================

BUNDLE_VERSION = (
    "CIC_TRAP4PHISH_MFL_CLIENT_2_0_1"
)

print(
    f"[BUNDLE CHECK] {BUNDLE_VERSION}"
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLIENTS = 3

DEFAULT_BATCH_SIZE = 64

DEFAULT_LOCAL_EPOCHS = 2

DEFAULT_LEARNING_RATE = 0.001

# Seed of the DATA split and client partition only. It is fixed at 42 in
# every experiment so the test sets are identical across runs. It does
# NOT control weight initialization, dropout masks or mini-batch order —
# those are seeded separately by set_run_seed() below.
SEED = 42


_SEEDED = False


def set_run_seed(seed: int, client_id: int) -> None:
    """
    Seed the sources of randomness that differ between training runs.

    Weight initialization, dropout masks and mini-batch order were
    previously unseeded, which is why two otherwise identical runs could
    produce very different models. Pass `seed` in the run config to make
    a run reproducible.

    Seeded ONCE per client process, not once per round. Flower calls
    train() again every round, so re-seeding there would hand every round
    the same dropout masks and the same mini-batch order — which is not
    what "seed the run" means, and would understate the run-to-run
    variance these seeds exist to measure. Seeding once lets the RNG
    stream advance across rounds exactly as it does unseeded.

    Each client is offset by its id so the three clients do not draw
    identical streams, while the run as a whole stays reproducible.
    """

    global _SEEDED

    if _SEEDED:
        return

    import random as _random

    effective = int(seed) * 1000 + int(client_id)

    _random.seed(effective)
    np.random.seed(effective)
    torch.manual_seed(effective)
    torch.cuda.manual_seed_all(effective)

    _SEEDED = True

    print(f"[SEED] client {client_id} seeded once with {effective}")


# ============================================================
# FLOWER CLIENT APP
# ============================================================

app = ClientApp()


# ============================================================
# CLIENT MODALITY VERIFICATION
# ============================================================

def get_client_modalities(
    client_id: int,
) -> Tuple[str, ...]:
    """
    Return the modalities available at this organization.
    """

    if client_id not in CLIENT_MODALITIES:

        raise RuntimeError(
            f"Unknown client ID: {client_id}"
        )

    modalities = tuple(
        CLIENT_MODALITIES[
            client_id
        ]
    )

    if not modalities:

        raise RuntimeError(
            f"Client {client_id} has no modalities."
        )

    return modalities


def get_client_data(
    client_id: int,
):
    """
    Load the modality datasets assigned to this client
    and verify the modality inventory.
    """

    all_data = build_client_data()

    if client_id not in all_data:

        raise RuntimeError(
            f"No data definition for Client {client_id}."
        )

    expected_modalities = set(
        get_client_modalities(
            client_id
        )
    )

    actual_modalities = set(
        all_data[
            client_id
        ].keys()
    )

    if actual_modalities != (
        expected_modalities
    ):

        raise RuntimeError(
            f"Client {client_id} modality mismatch. "
            f"Expected {expected_modalities}, "
            f"got {actual_modalities}."
        )

    print()
    print(
        "=" * 72
    )

    print(
        f"[MFL CLIENT] Client {client_id}"
    )

    print(
        "[MFL CLIENT] Modalities: "
        + ", ".join(
            get_client_modalities(
                client_id
            )
        )
    )

    print(
        "=" * 72
    )

    for modality in (
        get_client_modalities(
            client_id
        )
    ):

        X_modality, y_modality = (
            all_data[
                client_id
            ][
                modality
            ]
        )

        benign = int(
            (y_modality == 0).sum()
        )

        malicious = int(
            (y_modality == 1).sum()
        )

        malicious_rate = (
            malicious / len(y_modality)
            if len(y_modality) > 0
            else 0.0
        )

        print(
            f"[MFL CLIENT] {modality}: "
            f"samples={len(y_modality)} | "
            f"benign={benign} | "
            f"malicious={malicious} | "
            f"malicious_rate="
            f"{malicious_rate:.3f}"
        )

    print(
        "=" * 72
    )

    return all_data[
        client_id
    ]


# ============================================================
# TRAINING DATA LOADER
# ============================================================

def build_training_loader(
    X_modality: np.ndarray,
    y_modality: np.ndarray,
    modality: str,
    batch_size: int,
) -> DataLoader:
    """
    Create a local training DataLoader.

    An internal 80/20 split is used:
        80% local training
        20% local validation

    The modality scaler is fitted only on that modality's
    global training data in data.py.
    """

    (
        X_train,
        _,
        y_train,
        _,
    ) = train_test_split(
        X_modality,
        y_modality,
        test_size=0.20,
        random_state=SEED,
        stratify=y_modality,
    )

    modality_scaler = scaler(
        modality
    )

    X_train_scaled = (
        modality_scaler
        .transform(
            X_train
        )
        .astype(
            np.float32
        )
    )

    dataset = TensorDataset(
        torch.tensor(
            X_train_scaled,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_train,
            dtype=torch.float32,
        ),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )


# ============================================================
# LOCAL MODALITY TRAINING
# ============================================================

def train_modality(
    model: MultiModalMFLModel,
    modality: str,
    train_loader: DataLoader,
    device: torch.device,
    proximal_mu: float,
    global_state_dict: Dict[
        str,
        torch.Tensor,
    ],
    local_epochs: int,
    learning_rate: float,
) -> Tuple[float, int]:
    """
    Train one modality-specific encoder together with
    the shared classifier.

    FedAvg:
        proximal_mu = 0.0

    FedProx:
        proximal_mu > 0.0

    The proximal term is applied only to:

        encoders.<active_modality>
        shared_classifier
    """

    model.train()

    criterion = (
        nn.BCEWithLogitsLoss()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # Global parameter snapshot for FedProx
    # --------------------------------------------------------

    global_parameters = None

    if proximal_mu > 0.0:

        global_parameters = {
            name: tensor.detach()
            .clone()
            .to(device)

            for name, tensor
            in global_state_dict.items()
        }

    final_loss = 0.0

    total_samples = 0

    # --------------------------------------------------------
    # Local epochs
    # --------------------------------------------------------

    for _ in range(
        local_epochs
    ):

        running_loss = 0.0

        epoch_samples = 0

        for (
            X_batch,
            y_batch,
        ) in train_loader:

            X_batch = X_batch.to(
                device
            )

            y_batch = y_batch.to(
                device
            )

            optimizer.zero_grad()

            # ------------------------------------------------
            # Forward through the active modality only.
            # ------------------------------------------------

            logits = (
                model.forward_single(
                    modality,
                    X_batch,
                )
            )

            classification_loss = (
                criterion(
                    logits,
                    y_batch,
                )
            )

            loss = (
                classification_loss
            )

            # ------------------------------------------------
            # FedProx proximal regularization
            # ------------------------------------------------

            if (
                proximal_mu > 0.0
                and global_parameters
                is not None
            ):

                proximal_term = torch.zeros(
                    1,
                    device=device,
                )

                allowed_prefixes = (
                    f"encoders.{modality}.",
                    "shared_classifier.",
                )

                for (
                    name,
                    parameter,
                ) in model.named_parameters():

                    if name.startswith(
                        allowed_prefixes
                    ):

                        proximal_term += (
                            torch.sum(
                                (
                                    parameter
                                    - global_parameters[
                                        name
                                    ]
                                ) ** 2
                            )
                        )

                loss = (
                    classification_loss
                    + (
                        proximal_mu
                        / 2.0
                    )
                    * proximal_term
                )

            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            loss.backward()

            optimizer.step()

            batch_size = len(
                y_batch
            )

            running_loss += (
                loss.item()
                * batch_size
            )

            epoch_samples += (
                batch_size
            )

        total_samples = (
            epoch_samples
        )

        final_loss = (
            running_loss
            / epoch_samples
        )

    return (
        final_loss,
        total_samples,
    )


# ============================================================
# TRAIN
# ============================================================

@app.train()
def train(
    msg: Message,
    context: Context,
):
    """
    Perform local training for one organization.

    Each organization trains all modalities it possesses.

    The full model state is returned.

    IMPORTANT:
    MetricRecord contains numeric values only.
    """

    # --------------------------------------------------------
    # Client identity
    # --------------------------------------------------------

    client_id = int(
        context.node_config[
            "partition-id"
        ]
    )

    num_partitions = int(
        context.node_config[
            "num-partitions"
        ]
    )

    if num_partitions != NUM_CLIENTS:

        raise RuntimeError(
            f"Expected {NUM_CLIENTS} simulated clients, "
            f"got {num_partitions}."
        )

    # Reproducibility: seed weight init, dropout and batch order when the
    # run config supplies a seed. Without it these stay unseeded, which is
    # the behaviour of the originally released runs.
    run_seed = msg.content["config"].get("seed", -1)

    if int(run_seed) >= 0:
        set_run_seed(int(run_seed), client_id)

    # --------------------------------------------------------
    # Receive global model
    # --------------------------------------------------------

    global_state_dict = (
        msg.content[
            "arrays"
        ].to_torch_state_dict()
    )

    model = MultiModalMFLModel()

    model.load_state_dict(
        global_state_dict
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    config = msg.content[
        "config"
    ]

    learning_rate = float(
        config.get(
            "learning-rate",
            DEFAULT_LEARNING_RATE,
        )
    )

    local_epochs = int(
        config.get(
            "local-epochs",
            DEFAULT_LOCAL_EPOCHS,
        )
    )

    batch_size = int(
        config.get(
            "batch-size",
            DEFAULT_BATCH_SIZE,
        )
    )

    proximal_mu = float(
        config.get(
            "proximal-mu",
            0.0,
        )
    )

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if learning_rate <= 0.0:

        raise ValueError(
            f"Learning rate must be > 0, "
            f"got {learning_rate}"
        )

    if local_epochs <= 0:

        raise ValueError(
            f"Local epochs must be > 0, "
            f"got {local_epochs}"
        )

    if batch_size <= 0:

        raise ValueError(
            f"Batch size must be > 0, "
            f"got {batch_size}"
        )

    if proximal_mu < 0.0:

        raise ValueError(
            f"Proximal mu must be >= 0, "
            f"got {proximal_mu}"
        )

    # --------------------------------------------------------
    # Load client data
    # --------------------------------------------------------

    client_data = (
        get_client_data(
            client_id
        )
    )

    modalities = (
        get_client_modalities(
            client_id
        )
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # --------------------------------------------------------
    # Tracking
    # --------------------------------------------------------

    modality_losses: Dict[
        str,
        float,
    ] = {}

    modality_sample_counts: Dict[
        str,
        int,
    ] = {}

    total_samples = 0

    total_weighted_loss = 0.0

    # --------------------------------------------------------
    # Train every locally available modality
    # --------------------------------------------------------

    for modality in modalities:

        X_modality, y_modality = (
            client_data[
                modality
            ]
        )

        num_modality_samples = (
            len(
                y_modality
            )
        )

        if num_modality_samples == 0:

            raise RuntimeError(
                f"Client {client_id} has "
                f"zero samples for {modality}."
            )

        train_loader = (
            build_training_loader(
                X_modality,
                y_modality,
                modality,
                batch_size,
            )
        )

        loss, _ = (
            train_modality(
                model=model,
                modality=modality,
                train_loader=train_loader,
                device=device,
                proximal_mu=proximal_mu,
                global_state_dict=global_state_dict,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
            )
        )

        modality_losses[
            modality
        ] = float(
            loss
        )

        modality_sample_counts[
            modality
        ] = int(
            num_modality_samples
        )

        total_samples += (
            num_modality_samples
        )

        total_weighted_loss += (
            loss
            * num_modality_samples
        )

        print(
            f"[MFL TRAIN] "
            f"Client {client_id} | "
            f"{modality} | "
            f"samples={num_modality_samples} | "
            f"loss={loss:.6f}"
        )

    # --------------------------------------------------------
    # Overall weighted local loss
    # --------------------------------------------------------

    if total_samples <= 0:

        raise RuntimeError(
            f"Client {client_id} "
            "has no training samples."
        )

    weighted_loss = (
        total_weighted_loss
        / total_samples
    )

    # --------------------------------------------------------
    # FLOWER METRICS
    #
    # IMPORTANT:
    # No strings are stored in MetricRecord.
    # --------------------------------------------------------

    metrics = {

        "train_loss":
            float(
                weighted_loss
            ),

        "num-examples":
            int(
                total_samples
            ),

        # Numeric modality availability flags.
        "active-PDF":
            int(
                "PDF" in modalities
            ),

        "active-HTML":
            int(
                "HTML" in modalities
            ),

        "active-Word":
            int(
                "Word" in modalities
            ),

        "active-Excel":
            int(
                "Excel" in modalities
            ),
    }

    # --------------------------------------------------------
    # Modality-specific sample counts.
    #
    # These are used by the server for block-wise aggregation.
    # --------------------------------------------------------

    for modality in (
        "PDF",
        "HTML",
        "Word",
        "Excel",
    ):

        metrics[
            f"samples-{modality}"
        ] = int(
            modality_sample_counts.get(
                modality,
                0,
            )
        )

    # --------------------------------------------------------
    # Diagnostic output
    # --------------------------------------------------------

    print()
    print(
        f"[MFL METRICS] Client {client_id}"
    )

    print(
        f"[MFL METRICS] "
        f"train_loss={metrics['train_loss']:.6f}"
    )

    print(
        f"[MFL METRICS] "
        f"num-examples={metrics['num-examples']}"
    )

    print(
        f"[MFL METRICS] "
        f"active-PDF={metrics['active-PDF']}"
    )

    print(
        f"[MFL METRICS] "
        f"active-HTML={metrics['active-HTML']}"
    )

    print(
        f"[MFL METRICS] "
        f"active-Word={metrics['active-Word']}"
    )

    print(
        f"[MFL METRICS] "
        f"active-Excel={metrics['active-Excel']}"
    )

    print(
        "=" * 72
    )

    # --------------------------------------------------------
    # Return updated global model
    # --------------------------------------------------------

    return Message(

        content=RecordDict(

            {
                "arrays":
                    ArrayRecord(
                        model.state_dict()
                    ),

                "metrics":
                    MetricRecord(
                        metrics
                    ),
            }
        ),

        reply_to=msg,
    )


# ============================================================
# EVALUATE
# ============================================================

@app.evaluate()
def evaluate(
    msg: Message,
    context: Context,
):
    """
    Perform client-side validation.

    This is NOT the final global test evaluation.

    The final research evaluation should be performed separately
    on untouched global test sets.
    """

    # --------------------------------------------------------
    # Client identity
    # --------------------------------------------------------

    client_id = int(
        context.node_config[
            "partition-id"
        ]
    )

    num_partitions = int(
        context.node_config[
            "num-partitions"
        ]
    )

    if num_partitions != NUM_CLIENTS:

        raise RuntimeError(
            f"Expected {NUM_CLIENTS} clients, "
            f"got {num_partitions}."
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = MultiModalMFLModel()

    model.load_state_dict(
        msg.content[
            "arrays"
        ].to_torch_state_dict()
    )

    model.eval()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    criterion = (
        nn.BCEWithLogitsLoss()
    )

    # --------------------------------------------------------
    # Client data
    # --------------------------------------------------------

    client_data = (
        get_client_data(
            client_id
        )
    )

    modalities = (
        get_client_modalities(
            client_id
        )
    )

    # --------------------------------------------------------
    # Accumulators
    # --------------------------------------------------------

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    # --------------------------------------------------------
    # Evaluate each local modality
    # --------------------------------------------------------

    with torch.no_grad():

        for modality in modalities:

            X_modality, y_modality = (
                client_data[
                    modality
                ]
            )

            (
                _,
                X_val,
                _,
                y_val,
            ) = train_test_split(
                X_modality,
                y_modality,
                test_size=0.20,
                random_state=SEED,
                stratify=y_modality,
            )

            modality_scaler = scaler(
                modality
            )

            X_val_scaled = (
                modality_scaler
                .transform(
                    X_val
                )
                .astype(
                    np.float32
                )
            )

            X_tensor = torch.tensor(
                X_val_scaled,
                dtype=torch.float32,
            ).to(
                device
            )

            y_tensor = torch.tensor(
                y_val,
                dtype=torch.float32,
            ).to(
                device
            )

            logits = (
                model.forward_single(
                    modality,
                    X_tensor,
                )
            )

            loss = criterion(
                logits,
                y_tensor,
            )

            probabilities = (
                torch.sigmoid(
                    logits
                )
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            n = len(
                y_tensor
            )

            correct = int(
                (
                    predictions
                    == y_tensor
                ).sum()
            )

            total_loss += (
                loss.item()
                * n
            )

            total_correct += (
                correct
            )

            total_samples += (
                n
            )

    # --------------------------------------------------------
    # Final local validation metrics
    # --------------------------------------------------------

    if total_samples <= 0:

        raise RuntimeError(
            f"Client {client_id} "
            "has no validation samples."
        )

    eval_loss = (
        total_loss
        / total_samples
    )

    eval_accuracy = (
        total_correct
        / total_samples
    )

    print(
        f"[MFL EVAL] "
        f"Client {client_id} | "
        f"samples={total_samples} | "
        f"loss={eval_loss:.6f} | "
        f"accuracy={eval_accuracy:.4f}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # MetricRecord values are numeric only.
    # --------------------------------------------------------

    return Message(

        content=RecordDict(

            {
                "metrics":
                    MetricRecord(
                        {
                            "eval_loss":
                                float(
                                    eval_loss
                                ),

                            "eval_accuracy":
                                float(
                                    eval_accuracy
                                ),

                            "num-examples":
                                int(
                                    total_samples
                                ),
                        }
                    )
            }
        ),

        reply_to=msg,
    )