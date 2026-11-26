"""
Core wrapper of transformer_mg_my: Meta Guidance Transformer (official port)
with Glocal alignment hooks, incl. the MetaGlocal-IB variants:

- contras_2   (M1): standard Glocal alignment; each branch computes its OWN
                     guidance internally (official MG behavior).
- mg_shared   (M2): reference branch normalized/embedded with the STUDENT's
                     guidance (shared mask-conditioned structural context).
- mg_meta     (M3): M2 + guidance-weighted cosine alignment (MetaGlocal-IB).
"""
import torch
import torch.nn as nn

from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import Criterion, MAE

from .backbone import BackboneTransformerMG

from ..loss import (
    MyContrastiveLoss_v1,
    MyContrastiveLoss_v2,
    compute_global_alignment,
)


class _TransformerMG(ModelCore):
    def __init__(
        self,
        loss_type: str,
        loss_weight: list,
        align_type: str,
        rel_weight: float = 0.1,
        point_scale: float = 1.0,
        grad_threshold: float = 0.0,
        gate_prob: float = 0.5,
        missing_rate: float = 0.5,
        ref_fidelity: str = "released_code",
        ref_k: float = 0.5,
        n_layers: int = 2,
        n_steps: int = 96,
        n_features: int = 7,
        d_model: int = 128,
        n_heads: int = 4,
        d_k: int = 64,
        d_v: int = 64,
        d_ffn: int = 128,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        mg_k: int = 3,
        mg_r: int = 3,
        ORT_weight: float = 1,
        MIT_weight: float = 1,
        training_loss: Criterion = MAE,
        validation_metric: Criterion = None,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type
        self.rel_weight = rel_weight
        self.point_scale = point_scale
        self.grad_threshold = grad_threshold
        self.gate_prob = gate_prob
        self.missing_rate = missing_rate
        self.ref_fidelity = ref_fidelity
        self.ref_k = ref_k
        self._mae_criterion = MAE()
        self.n_features = n_features
        self.n_layers = n_layers
        self.n_steps = n_steps
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight
        self.training_loss = training_loss
        if validation_metric is None or validation_metric.__class__.__name__ == "Criterion":
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

        self.encoder = BackboneTransformerMG(
            n_steps, n_features, n_layers, d_model, n_heads, d_k, d_v, d_ffn,
            dropout, attn_dropout, k=mg_k, r=mg_r,
        )

        # alignment projection acts on the encoder output [B, T, 2*d_model]
        self.contrastive_projection = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.ReLU(),
            nn.Linear(2 * d_model, 2 * d_model),
        )

        self.contrastive_loss_v1 = MyContrastiveLoss_v1()
        self.contrastive_loss_v2 = MyContrastiveLoss_v2()

    def forward(self, inputs: dict) -> dict:
        if self.training:
            X, X_ori, missing_mask = (
                inputs["X"], inputs["X_ori"], inputs["missing_mask"],
            )  # [B, T, N]
        else:
            X, missing_mask = inputs["X"], inputs["missing_mask"]  # [B, T, N]

        # --- student branch (official MG pipeline) ---
        reconstruction, enc_out, guidance = self.encoder.forward_student(X, missing_mask)

        X_obs_z_contras = enc_out
        X_obs_p_contras = self.contrastive_projection(X_obs_z_contras)
        if self.training:
            ref_mask = inputs.get("X_ori_mask", torch.ones_like(missing_mask))
            shared_guidance = (
                guidance if self.align_type in ("mg_shared", "mg_meta") else None
            )
            X_ori_z_contras = self.encoder.forward_reference(
                X_ori, ref_mask, shared_guidance=shared_guidance
            )
            X_ori_p_contras = self.contrastive_projection(X_ori_z_contras)
        else:
            X_ori_z_contras = None
            X_ori_p_contras = None

        # replace the observed part with values from X
        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction

        results = {
            "imputed_data": imputed_data,
            "reconstruction": reconstruction,
            "enc_out": enc_out,
            "guidance": guidance,  # [B, T, N] student guidance (for M3 weighting)
            "X_obs_z_contras": X_obs_z_contras,  # [B, T, 2*d_model]
            "X_obs_p_contras": X_obs_p_contras,
            "X_ori_z_contras": X_ori_z_contras,
            "X_ori_p_contras": X_ori_p_contras,
            "X_clean_z_contras": None,
            "X_clean_p_contras": None,
        }

        return results

    def calc_criterion(self, inputs: dict) -> dict:
        results = self.forward(inputs)
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        if self.training:
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]

            ORT_loss = self.ORT_weight * self.training_loss(
                results["reconstruction"], X, missing_mask
            )
            MIT_loss = self.MIT_weight * self.training_loss(
                results["reconstruction"], X_ori, indicating_mask
            )
            loss = ORT_loss + MIT_loss

            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss

            results["Contrastive_loss_v1"] = self.contrastive_loss_v1(results=results)
            results["Contrastive_loss_v2"] = self.contrastive_loss_v2(results=results)
            results["Alignment_loss"] = 0

            results["loss"] = 0.0
            if "1" in self.loss_type:
                results["loss"] += loss * self.loss_weight[0]
            if "3" in self.loss_type:
                results["loss"] += compute_global_alignment(
                    results=results,
                    align_type=self.align_type,
                    align_weight=self.loss_weight[2],
                    rel_weight=self.rel_weight,
                    point_scale=self.point_scale,
                )
        else:
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
            results["metric"] = self.validation_metric(
                results["reconstruction"], X_ori, indicating_mask
            )
            results["metric_mae"] = self._mae_criterion(
                results["reconstruction"], X_ori, indicating_mask
            )

        return results
