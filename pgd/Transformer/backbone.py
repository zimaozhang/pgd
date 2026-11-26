"""
Backbone of transformer_my: the vanilla Transformer imputation encoder from
PyPOTS (SaitsEmbedding -> TransformerEncoder -> output projection), returning
the encoder output for the alignment hooks.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from pypots.nn.modules.saits import SaitsEmbedding
from pypots.nn.modules.transformer import TransformerEncoder


class BackboneTransformer(nn.Module):
    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ffn: int,
        dropout: float,
        attn_dropout: float,
    ):
        super().__init__()

        # concatenate the feature vector and missing mask, hence double the number of features
        actual_n_features = n_features * 2

        self.embedding = SaitsEmbedding(
            actual_n_features,
            d_model,
            with_pos=True,
            n_max_steps=n_steps,
            dropout=dropout,
        )
        self.encoder = TransformerEncoder(
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )
        self.output_projection = nn.Linear(d_model, n_features)

    def forward(
        self, X, missing_mask, attn_mask: Optional = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_X = self.embedding(X, missing_mask)
        enc_output, _ = self.encoder(input_X, attn_mask)
        reconstruction = self.output_projection(enc_output)
        return enc_output, reconstruction
