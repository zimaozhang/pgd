"""
The core wrapper of transformer_my: vanilla Transformer imputation encoder
(PyPOTS structure) with the Glocal-IB alignment hooks (identical to the other
_MY models) plus the Relation Alignment variants.
"""

import torch
import torch.nn as nn

from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import Criterion, MAE

from .backbone import BackboneTransformer

from ..loss import (
    MyContrastiveLoss_v1,
    MyContrastiveLoss_v2,
    MyAlignmentLoss,
    compute_global_alignment,
    compute_gated_reference_alignment,
)


class _TransformerMY(ModelCore):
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
        n_layers: int = 2,
        n_steps: int = 96,
        n_features: int = 7,
        d_model: int = 256,
        n_heads: int = 4,
        d_k: int = 64,
        d_v: int = 64,
        d_ffn: int = 128,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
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

        self.encoder = BackboneTransformer(
            n_steps,
            n_features,
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )

        self.contrastive_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        if self.align_type == "FM_align":
            print("!!!!!!!!!! Using foundation model (Time-MoE 50M Frozen) !!!!!!!!!!")
            # `transformers` is an optional dependency, only required by FM_align.
            from transformers import AutoModelForCausalLM
            self.foundation_model = AutoModelForCausalLM.from_pretrained(
                "../Time-MoE/TimeMoE-50M",
                device_map="cuda",  # use "cpu" for CPU inference, and "cuda" for GPU inference.
                trust_remote_code=True,
            )
            self.foundation_model.requires_grad_(False)
            self.alignment_projection = nn.Sequential(
                nn.Linear(d_model, n_features),
                nn.ReLU(),
                nn.Linear(n_features, n_features),
            )
        else:
            self.foundation_model = None
            self.alignment_projection = None

        self.contrastive_loss_v1 = MyContrastiveLoss_v1()
        self.contrastive_loss_v2 = MyContrastiveLoss_v2()
        self.alignment_loss = MyAlignmentLoss()

    def forward(self, inputs: dict) -> dict:
        if self.training:
            X, X_ori, missing_mask = (
                inputs["X"],
                inputs["X_ori"],
                inputs["missing_mask"],
            )  # [B, T, N]
        else:
            X, missing_mask = (
                inputs["X"],
                inputs["missing_mask"],
            )  # [B, T, N]

        if self.align_type == "FM_align":
            X_foundation = self.foundation_model.generate(
                X.reshape(-1, self.n_features), max_new_tokens=self.n_features
            )[:, -self.n_features :].reshape(X.shape[0], -1, self.n_features)
        else:
            X_foundation = None

        # Transformer processing
        enc_output, reconstruction = self.encoder(X, missing_mask)

        X_obs_z_contras = enc_output
        X_obs_p_contras = self.contrastive_projection(X_obs_z_contras)
        if self.training:
            # only get the embedding of X_ori
            ref_mask = inputs.get("X_ori_mask", torch.ones_like(missing_mask))
            X_ori_z_contras = self.encoder(
                X_ori, ref_mask
            )[0]
            X_ori_p_contras = self.contrastive_projection(X_ori_z_contras)
            if inputs.get("X_ori_clean") is not None:
                # GCRA: additionally compute the clean-reference branch
                X_clean_z_contras = self.encoder(
                    inputs["X_ori_clean"], torch.ones_like(missing_mask)
                )[0]
                X_clean_p_contras = self.contrastive_projection(X_clean_z_contras)
            else:
                X_clean_z_contras = None
                X_clean_p_contras = None
        else:
            X_ori_z_contras = None
            X_ori_p_contras = None
            X_clean_z_contras = None
            X_clean_p_contras = None
        if self.align_type == "FM_align":
            X_ori_align = self.alignment_projection(X_obs_z_contras)  # [B, N, T]
        else:
            X_ori_align = None

        # replace the observed part with values from X
        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction

        # ensemble the results as a dictionary for return
        results = {
            "imputed_data": imputed_data,
            "reconstruction": reconstruction,
            "enc_out": enc_output,
            "X_obs_z_contras": X_obs_z_contras,  # [B, T, D]
            "X_obs_p_contras": X_obs_p_contras,  # [B, T, D]
            "X_ori_z_contras": X_ori_z_contras,  # [B, T, D]
            "X_ori_p_contras": X_ori_p_contras,  # [B, T, D]
            "X_clean_z_contras": X_clean_z_contras,  # [B, T, D]
            "X_clean_p_contras": X_clean_p_contras,  # [B, T, D]
            "X_foundation": X_foundation,  # [B, N, T]
            "X_ori_align": X_ori_align,  # [B, N, T]
        }

        return results

    def calc_criterion(self, inputs: dict) -> dict:
        results = self.forward(inputs)
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        if (
            self.training
        ):  # if in the training mode (the training stage), return loss result from training_loss
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]

            # ORT: observed reconstruction task (mirrors the PyPOTS Transformer SaitsLoss)
            ORT_loss = self.ORT_weight * self.training_loss(
                results["reconstruction"], X, missing_mask
            )
            # MIT: masked imputation task
            MIT_loss = self.MIT_weight * self.training_loss(
                results["reconstruction"], X_ori, indicating_mask
            )
            loss = ORT_loss + MIT_loss

            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss

            results["Contrastive_loss_v1"] = self.contrastive_loss_v1(results=results)
            results["Contrastive_loss_v2"] = self.contrastive_loss_v2(results=results)
            if self.align_type == "FM_align":
                results["Alignment_loss"] = self.alignment_loss(results=results)
            else:
                results["Alignment_loss"] = 0

            results["loss"] = 0.0
            if "1" in self.loss_type:
                results["loss"] += loss * self.loss_weight[0]
            if "3" in self.loss_type:
                if self.align_type == "rwcr":
                    # reliability of the released reference per timestep:
                    # fraction of features observed at each timestep (q in [B,T])
                    results["ref_obs_mask"] = (
                        missing_mask + indicating_mask
                    ).clamp(max=1.0).mean(dim=2)
                if self.align_type in ("gcra", "gcra_nofallback", "random_gate", "missing_rate_gate"):
                    results["loss"] += compute_gated_reference_alignment(
                        results=results,
                        align_type=self.align_type,
                        align_weight=self.loss_weight[2],
                        tau=self.grad_threshold,
                        gate_prob=self.gate_prob,
                        missing_rate=self.missing_rate,
                    )
                else:
                    results["loss"] += compute_global_alignment(
                        results=results,
                        align_type=self.align_type,
                        align_weight=self.loss_weight[2],
                        rel_weight=self.rel_weight,
                        point_scale=self.point_scale,
                    )
        else:  # if in the eval mode (the validation stage), return metric result from validation_metric
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
            results["metric"] = self.validation_metric(
                results["reconstruction"], X_ori, indicating_mask
            )
            results["metric_mae"] = self._mae_criterion(
                results["reconstruction"], X_ori, indicating_mask
            )

        return results
