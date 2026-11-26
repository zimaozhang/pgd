"""
Deployment export for PGD: the inference model is the student Transformer
WITHOUT the (alignment-era, KD-unused) contrastive projection and without
teacher/heads. Exported state dict contains only encoder + output_projection.
"""
import copy

import torch
import torch.nn as nn


class DeploymentStudent(nn.Module):
    """Minimal inference graph: the student encoder (which contains the
    output projection) -> impute. No alignment projection, no teacher/heads."""

    def __init__(self, encoder, n_steps=96):
        super().__init__()
        self.encoder = encoder
        self.n_steps = n_steps

    def forward(self, X, missing_mask):
        enc_out, reconstruction = self.encoder(X, missing_mask)
        imputed = missing_mask * X + (1 - missing_mask) * reconstruction
        return imputed


def export_deployment_state_dict(student_core):
    """Return {name: tensor} containing only the inference-relevant params."""
    out = {}
    for name, p in student_core.state_dict().items():
        if name.startswith("contrastive_projection"):
            continue  # alignment-era module, unused by KD modes
        out[name] = p
    return out


def build_deployment_model(student_core):
    """Build a DeploymentStudent with the same inference weights (deep copy)."""
    enc = copy.deepcopy(student_core.encoder)
    model = DeploymentStudent(enc)
    model.eval()
    return model
