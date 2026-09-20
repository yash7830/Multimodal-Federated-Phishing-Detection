"""
CIC-Trap4Phish Multimodal Federated Learning model.

Each modality has its own input adapter/encoder.

PDF:
    10 -> 32

HTML:
    13 -> 32

Word:
    10 -> 32

Excel:
    10 -> 32

All modalities share:
    32-D latent representation
    shared classifier

This allows:
    - modality-specific input spaces
    - shared federated representation
    - missing modality support
    - modality-aware aggregation
"""

from __future__ import annotations

import torch

from torch import nn


MODALITIES = (
    "PDF",
    "HTML",
    "Word",
    "Excel",
)


INPUT_DIMS = {
    "PDF": 10,
    "HTML": 13,
    "Word": 10,
    "Excel": 10,
}


LATENT_DIM = 32


class ModalityEncoder(nn.Module):
    """
    Modality-specific encoder.

    Input:
        modality-specific feature vector

    Output:
        shared 32-dimensional representation
    """

    def __init__(
        self,
        input_dim: int,
    ) -> None:

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20,
            ),

            nn.Linear(
                32,
                32,
            ),

            nn.ReLU(),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.network(x)


class SharedClassifier(nn.Module):
    """
    Shared classifier operating on the common latent space.
    """

    def __init__(
        self,
        input_dim: int = LATENT_DIM,
    ) -> None:

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20,
            ),

            nn.Linear(
                32,
                1,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.network(
            x
        ).squeeze(1)


class MultiModalMFLModel(nn.Module):
    """
    Complete multimodal federated model.

    Each modality is independently encoded into the same
    latent representation.

    The shared classifier operates on the latent representation.

    For a single-modality input:
        modality -> encoder -> classifier

    For multiple modalities:
        each available modality -> encoder
        embeddings -> mean fusion -> classifier

    Mean fusion is used initially because our four datasets
    are not sample-aligned. It avoids inventing paired samples.
    """

    def __init__(self) -> None:

        super().__init__()

        self.encoders = nn.ModuleDict(
            {
                modality: ModalityEncoder(
                    INPUT_DIMS[modality]
                )
                for modality in MODALITIES
            }
        )

        self.shared_classifier = (
            SharedClassifier()
        )

    def encode(
        self,
        modality: str,
        x: torch.Tensor,
    ) -> torch.Tensor:

        if modality not in MODALITIES:

            raise ValueError(
                f"Unknown modality: {modality}"
            )

        return self.encoders[
            modality
        ](x)

    def classify_embedding(
        self,
        embedding: torch.Tensor,
    ) -> torch.Tensor:

        return self.shared_classifier(
            embedding
        )

    def forward_single(
        self,
        modality: str,
        x: torch.Tensor,
    ) -> torch.Tensor:

        embedding = self.encode(
            modality,
            x,
        )

        return self.classify_embedding(
            embedding
        )

    def forward_multimodal(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Fuse all available modality embeddings.

        Inputs may contain any non-empty subset of:

            PDF
            HTML
            Word
            Excel
        """

        embeddings = []

        for modality, x in inputs.items():

            embeddings.append(
                self.encode(
                    modality,
                    x,
                )
            )

        if not embeddings:

            raise ValueError(
                "At least one modality is required."
            )

        fused_embedding = torch.stack(
            embeddings,
            dim=0,
        ).mean(
            dim=0
        )

        return self.classify_embedding(
            fused_embedding
        )


def modality_parameter_names(
    modality: str,
) -> set[str]:

    if modality not in MODALITIES:

        raise ValueError(
            f"Unknown modality: {modality}"
        )

    prefix = (
        f"encoders.{modality}."
    )

    return {
        name
        for name in MultiModalMFLModel()
        .state_dict()
        .keys()
        if name.startswith(prefix)
    }


def shared_parameter_names() -> set[str]:

    return {
        name
        for name in MultiModalMFLModel()
        .state_dict()
        .keys()
        if name.startswith(
            "shared_classifier."
        )
    }
