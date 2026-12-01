"""Sparse probabilistic profile head for EarthCARE reflectivity."""

import torch
import torch.nn as nn

from ..model_factory import ModelFactory


@ModelFactory.head("sparse_reflectivity_mixture_head")
class SparseReflectivityMixtureHead(nn.Module):
    """Project per-pixel decoder features to independent height distributions."""

    def __init__(
        self,
        decoder_channels=64,
        output_bins=206,
        num_components=3,
        head_dropout=0.0,
    ):
        super().__init__()
        if num_components < 1:
            raise ValueError("num_components must be at least one.")
        self.output_bins = int(output_bins)
        self.num_components = int(num_components)
        self.parameters_per_bin = 1 + 3 * self.num_components
        self.dropout = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.projection = nn.Linear(
            decoder_channels, self.output_bins * self.parameters_per_bin
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2:
            raise ValueError("Sparse mixture head expects (..., feature_channels).")
        output = self.projection(self.dropout(features))
        return output.reshape(
            *features.shape[:-1], self.output_bins, self.parameters_per_bin
        )
