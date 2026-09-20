"""
CIC-Trap4Phish Multimodal Federated Learning data layer.

The four datasets are NOT sample-aligned.

Therefore this module does NOT concatenate rows across modalities.

Instead:
    - each modality is kept independently
    - each modality has its own train/test split
    - each organization receives selected modalities
    - training occurs in a shared latent space
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEED = 42


def find_project_root() -> Path:
    """
    Locate the project root (the directory holding `dataset/`).

    `flwr run` stages the app into ~/.flwr/apps/<fab>/, so walking up
    from __file__ alone lands in the staging directory and results get
    written there instead of into the project. Resolution order:

        1. $CIC_TRAP4PHISH_ROOT, if set
        2. an ancestor of this file that contains dataset/
        3. an ancestor of the working directory that contains dataset/
        4. parents[2] of this file (original behaviour)
    """

    import os

    override = os.environ.get("CIC_TRAP4PHISH_ROOT")

    if override:

        candidate = Path(override).expanduser().resolve()

        if (candidate / "dataset").is_dir():
            return candidate

    here = Path(__file__).resolve()

    for candidate in (here, *here.parents):

        if (candidate / "dataset").is_dir():
            return candidate

    cwd = Path.cwd().resolve()

    for candidate in (cwd, *cwd.parents):

        if (candidate / "dataset").is_dir():
            return candidate

    return here.parents[2]


PROJECT_ROOT = find_project_root()


DATASETS = {

    "PDF": {
        "path": (
            PROJECT_ROOT
            / "dataset/PDF/PDF_Top10_features.csv"
        ),

        "features": [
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
    },

    "HTML": {
        "path": (
            PROJECT_ROOT
            / "dataset/HTML/HTML_Top13_Features.csv"
        ),

        "features": [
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
    },

    "Word": {
        "path": (
            PROJECT_ROOT
            / "dataset/Word/Word_Top10_Features.csv"
        ),

        "features": [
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
    },

    "Excel": {
        "path": (
            PROJECT_ROOT
            / "dataset/Excel/Excel_Top10_Features.csv"
        ),

        "features": [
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
    },
}


# ============================================================
# ORGANIZATION MODALITY AVAILABILITY
# ============================================================

CLIENT_MODALITIES = {
    0: ("PDF", "HTML"),
    1: ("HTML", "Word"),
    2: ("PDF", "Excel"),
}


# ============================================================
# DATA LOADING
# ============================================================

@lru_cache(maxsize=8)
def load_modality(
    modality: str,
):

    if modality not in DATASETS:

        raise ValueError(
            f"Unknown modality: {modality}"
        )

    config = DATASETS[
        modality
    ]

    path = config[
        "path"
    ]

    features = config[
        "features"
    ]

    if not path.exists():

        raise FileNotFoundError(
            f"{modality} dataset not found:\n"
            f"{path}"
        )

    df = pd.read_csv(
        path
    )

    required = features + [
        "label"
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{modality}: missing columns: "
            f"{missing}"
        )

    X = (
        df[features]
        .astype(np.float32)
        .to_numpy()
    )

    y = (
        df["label"]
        .astype(np.float32)
        .to_numpy()
    )

    print(
        f"[DATA] {modality}: "
        f"{len(df)} rows | "
        f"{len(features)} features | "
        f"benign={(y == 0).sum()} | "
        f"malicious={(y == 1).sum()}"
    )

    return X, y


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

@lru_cache(maxsize=16)
def global_split(
    modality: str,
):

    X, y = load_modality(
        modality
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=SEED,
            stratify=y,
        )
    )

    print(
        f"[SPLIT] {modality}: "
        f"train={len(y_train)} | "
        f"test={len(y_test)}"
    )

    return (
        X_train,
        y_train,
        X_test,
        y_test,
    )


# ============================================================
# TRAIN-ONLY SCALER
# ============================================================

@lru_cache(maxsize=16)
def scaler(
    modality: str,
):

    X_train, _, _, _ = (
        global_split(
            modality
        )
    )

    standard_scaler = (
        StandardScaler()
    )

    standard_scaler.fit(
        X_train
    )

    return standard_scaler


# ============================================================
# DETERMINISTIC MODALITY CLIENT SPLITS
# ============================================================

def split_modality_between_clients(
    modality: str,
    client_ids: tuple[int, ...],
):

    X_train, y_train, _, _ = (
        global_split(
            modality
        )
    )

    rng = np.random.default_rng(
        SEED
        + sum(client_ids)
        + len(modality)
    )

    # --------------------------------------------------------
    # Stratified class-specific split.
    # --------------------------------------------------------

    benign_indices = np.where(
        y_train == 0
    )[0]

    malicious_indices = np.where(
        y_train == 1
    )[0]

    rng.shuffle(
        benign_indices
    )

    rng.shuffle(
        malicious_indices
    )

    benign_splits = np.array_split(
        benign_indices,
        len(client_ids),
    )

    malicious_splits = np.array_split(
        malicious_indices,
        len(client_ids),
    )

    partitions = {}

    for index, client_id in enumerate(
        client_ids
    ):

        selected = np.concatenate(
            [
                benign_splits[
                    index
                ],
                malicious_splits[
                    index
                ],
            ]
        )

        rng.shuffle(
            selected
        )

        partitions[
            client_id
        ] = (
            X_train[selected],
            y_train[selected],
        )

    return partitions


# ============================================================
# ALL CLIENT DATA
# ============================================================

@lru_cache(maxsize=4)
def build_client_data():

    result = {
        client_id: {}
        for client_id
        in range(3)
    }

    # --------------------------------------------------------
    # Determine which clients possess each modality.
    # --------------------------------------------------------

    modality_clients = {}

    for client_id, modalities in (
        CLIENT_MODALITIES.items()
    ):

        for modality in modalities:

            modality_clients.setdefault(
                modality,
                [],
            ).append(
                client_id
            )

    # --------------------------------------------------------
    # Split each modality only among its capable clients.
    # --------------------------------------------------------

    for modality, client_ids in (
        modality_clients.items()
    ):

        modality_partitions = (
            split_modality_between_clients(
                modality,
                tuple(client_ids),
            )
        )

        for client_id, data in (
            modality_partitions.items()
        ):

            result[
                client_id
            ][modality] = data

    # --------------------------------------------------------
    # Print final client inventory.
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "[MFL] ORGANIZATION MODALITY INVENTORY"
    )
    print("=" * 72)

    for client_id in range(3):

        print(
            f"Client {client_id}: "
            f"{', '.join(CLIENT_MODALITIES[client_id])}"
        )

        for modality, (
            X_client,
            y_client,
        ) in result[
            client_id
        ].items():

            print(
                f"    {modality}: "
                f"samples={len(y_client)} | "
                f"benign={(y_client == 0).sum()} | "
                f"malicious={(y_client == 1).sum()}"
            )

    print("=" * 72)
    print()

    return result


# ============================================================
# CLIENT DATA
# ============================================================

def get_client_modalities(
    client_id: int,
):

    return CLIENT_MODALITIES[
        client_id
    ]


def get_client_dataset(
    client_id: int,
    modality: str,
):

    client_data = build_client_data()

    if modality not in client_data[
        client_id
    ]:

        raise ValueError(
            f"Client {client_id} does not "
            f"have modality {modality}"
        )

    return client_data[
        client_id
    ][modality]


# ============================================================
# TEST DATA
# ============================================================

def get_global_test_data(
    modality: str,
):

    _, _, X_test, y_test = (
        global_split(
            modality
        )
    )

    X_test_scaled = scaler(
        modality
    ).transform(
        X_test
    ).astype(
        np.float32
    )

    return (
        X_test_scaled,
        y_test,
    )
