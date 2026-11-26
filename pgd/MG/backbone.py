"""
Backbone of transformer_mg_my: the official Meta Guidance Transformer
(NeurIPS 2025), ported into the Glocal protocol.

Official structure (META_GUIDANCE_AUDIT.md):
  x_norm, G = GuidanceGenerator(x, 'norm', mask, x_interpolate)
  y = value_embedding(x_norm) + position_embedding(x_norm)
  z = weight_embedding(x_norm, G)          (Conv1d on x_norm * G)
  enc_out = Encoder(cat([y, z], dim=2))     # [B, T, 2*d_model]
  reconstruction = denorm(projection(enc_out))
"""
from typing import Tuple

import torch
import torch.nn as nn

from pypots.nn.modules.transformer import TransformerEncoder

from .MetaGuidance import GuidanceGenerator


class TokenEmbedding(nn.Module):
    """Official TokenEmbedding: circular Conv1d token embedding."""

    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding,
                                   padding_mode="circular", bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class PositionalEmbedding(nn.Module):
    """Official fixed sin/cos positional embedding (max_len=5000)."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(torch.log(torch.tensor(10000.0)) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class WeightEmbedding(nn.Module):
    """Official WeightEmbedding: circular Conv1d on (x * guidance)."""

    def __init__(self, c_in, d_model):
        super().__init__()
        self.d_model = d_model
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding,
                                   padding_mode="circular", bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x, weight):
        return self.tokenConv((x * weight).permute(0, 2, 1)).transpose(1, 2)


class BackboneTransformerMG(nn.Module):
    """Meta Guidance Transformer backbone (official structure, pypots encoder stack)."""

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
        k: int = 3,
        r: int = 3,
    ):
        super().__init__()
        self.guidance_gen = GuidanceGenerator(d_feature=n_features, seq_len=n_steps, k=k, r=r)
        self.value_embedding = TokenEmbedding(n_features, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.weight_embedding = WeightEmbedding(n_features, d_model)
        self.encoder = TransformerEncoder(
            n_layers, 2 * d_model, n_heads, d_k, d_v, d_ffn, dropout, attn_dropout
        )
        self.output_projection = nn.Linear(2 * d_model, n_features)
        self.dropout = nn.Dropout(p=dropout)

    def embed(self, x_norm: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        y = self.value_embedding(x_norm) + self.position_embedding(x_norm)
        z = self.weight_embedding(x_norm, guidance)
        return self.dropout(torch.cat([y, z], dim=2))

    def encode(self, x_norm: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        enc, _ = self.encoder(self.embed(x_norm, guidance))
        return enc

    def forward_student(
        self, X: torch.Tensor, missing_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Masked student branch. Returns (reconstruction, enc_out, guidance)."""
        x_interpolate = X.clone()  # official: interpolation commented out
        x_norm, guidance = self.guidance_gen(X, "norm", missing_mask, x_interpolate)
        enc_out = self.encode(x_norm, guidance)
        reconstruction = self.output_projection(enc_out)
        reconstruction = self.guidance_gen(reconstruction, "denorm", missing_mask, x_interpolate)
        return reconstruction, enc_out, guidance

    def forward_full(self, X, missing_mask):
        """SPGD teacher interface: returns
        (reconstruction, enc_out, G_NSG, G_PG, G_fused) with all guidance
        tensors detached (distillation targets)."""
        x_interpolate = X.clone()
        G_N, G_P, G_fused = self.guidance_gen._get_guidance_full(X, missing_mask, x_interpolate)
        x_norm, guidance = self.guidance_gen(X, "norm", missing_mask, x_interpolate)
        enc_out = self.encode(x_norm, guidance)
        reconstruction = self.output_projection(enc_out)
        reconstruction = self.guidance_gen(reconstruction, "denorm", missing_mask, x_interpolate)
        return reconstruction, enc_out, G_N, G_P, G_fused

    def forward_mode(self, X, missing_mask, mode: str):
        """SPGD teacher interface: forward with a single guidance component
        (mode in {'nsg', 'pg', 'meta'}) using the SAME frozen weights. Used
        for the per-sample guidance advantage computation."""
        x_interpolate = X.clone()
        G_N, G_P, G_fused = self.guidance_gen._get_guidance_full(X, missing_mask, x_interpolate)
        guidance = {"nsg": G_N, "pg": G_P, "meta": G_fused}[mode]
        x_norm = self.guidance_gen._normalize_given_guidance_stateful(X, missing_mask, guidance)
        enc_out = self.encode(x_norm, guidance)
        reconstruction = self.output_projection(enc_out)
        reconstruction = self.guidance_gen(reconstruction, "denorm", missing_mask, x_interpolate)
        return reconstruction, enc_out

    def forward_reference(
        self,
        X_ref: torch.Tensor,
        ref_mask: torch.Tensor,
        shared_guidance: torch.Tensor = None,
    ) -> torch.Tensor:
        """Reference branch encoder output.

        shared_guidance=None -> the reference computes its OWN guidance
        (standard MG behavior). shared_guidance given -> the reference is
        normalized/embedded with the student's guidance (MetaGlocal-IB).

        NOTE: this path must be called AFTER forward_student's denormalization
        (forward_student's guidance_gen holds per-sample mean/stdev state).
        """
        if shared_guidance is not None:
            x_norm = self.guidance_gen._normalize_given_guidance(
                X_ref, ref_mask, shared_guidance
            )
            guidance = shared_guidance
        else:
            x_interpolate = X_ref.clone()
            x_norm, guidance = self.guidance_gen(X_ref, "norm", ref_mask, x_interpolate)
        enc_out = self.encode(x_norm, guidance)
        return enc_out
