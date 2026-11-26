"""PGD — Privileged Guidance Distillation for lightweight multivariate time-series imputation.

The Meta Guidance (MG) teacher is pre-trained and frozen; a lightweight Transformer
student distills the teacher's non-stationary and periodic guidance through two
training-only heads. At inference the teacher and heads are discarded, so the
deployment model is just the plain Transformer.
"""

from .SPGD.model import PGD, PGDWrapper
from .SPGD.deployment import build_deployment_model

__all__ = ["PGD", "PGDWrapper", "build_deployment_model"]
