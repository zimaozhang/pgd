import torch
import torch.nn as nn

from pypots.nn.modules.loss import Criterion, MAE, MSE, RMSE, MRE


class MyBasicLoss(nn.Module):
    def __init__(
        self,
        ORT_weight,  # ORT (Observed Reconstruction Task)
        MIT_weight,  # MIT (Masked Imputation Task)
        loss_calc_func: Criterion = MSE(),
    ):
        super().__init__()
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight
        self.loss_calc_func = loss_calc_func

    def forward(self, reconstruction, X_ori, missing_mask, indicating_mask):
        # calculate loss for the observed reconstruction task (ORT)
        ORT_loss = self.ORT_weight * self.loss_calc_func(
            reconstruction, X_ori, missing_mask
        )
        # calculate loss for the masked imputation task (MIT)
        MIT_loss = self.MIT_weight * self.loss_calc_func(
            reconstruction, X_ori, indicating_mask
        )
        # calculate the loss to back propagate for model updating
        loss = ORT_loss + MIT_loss
        return loss, ORT_loss, MIT_loss


class MyContrastiveLoss_v1(nn.Module):
    def __init__(
        self,
        loss_calc_func: Criterion = nn.CrossEntropyLoss(),
    ):
        super().__init__()
        self.loss_calc_func = loss_calc_func

    def forward(self, results):
        # calculate loss for the observed reconstruction task (ORT)
        X_obs_z, X_obs_p, X_ori_z, X_ori_p = (
            results["X_obs_z_contras"],
            results["X_obs_p_contras"],
            results["X_ori_z_contras"],
            results["X_ori_p_contras"],
        )

        X_obs_p = nn.functional.normalize(X_obs_p, dim=-1)
        X_ori_p = nn.functional.normalize(X_ori_p, dim=-1)
        X_ori_p = X_ori_p.detach()

        logit_pos_neg = torch.matmul(X_obs_p, X_ori_p.transpose(-1, -2))
        label_pos_neg = (
            torch.arange(X_obs_p.shape[1])
            .to(X_obs_p.device)
            .repeat(logit_pos_neg.shape[0], 1)
        )

        ContrastiveLoss = self.loss_calc_func(logit_pos_neg, label_pos_neg)

        # calculate the loss to back propagate for model updating
        return ContrastiveLoss


class MyContrastiveLoss_v2(nn.Module):
    def __init__(
        self,
        loss_calc_func: Criterion = nn.CosineSimilarity(eps=1e-8, dim=1),
    ):
        super().__init__()
        self.loss_calc_func = loss_calc_func

    def forward(self, results):
        # calculate loss for the observed reconstruction task (ORT)
        ContrastiveLoss = (
            1
            - (
                self.loss_calc_func(
                    results["X_obs_p_contras"],
                    results["X_ori_z_contras"].detach(),
                    # results["X_obs_z_contras"],
                    # results["X_ori_z_contras"].detach(),
                ).mean()
                # + self.loss_calc_func(
                #     results["X_ori_p"], results["X_obs_z"].detach()
                # ).mean()
            )
            # * 0.5
        )

        # calculate the loss to back propagate for model updating
        return ContrastiveLoss


class MyAlignmentLoss(nn.Module):
    def __init__(
        self,
        loss_calc_func: Criterion = nn.CosineSimilarity(eps=1e-8, dim=1),
    ):
        super().__init__()
        self.loss_calc_func = loss_calc_func

    def forward(self, results):
        # calculate loss for the observed reconstruction task (ORT)
        AlignmentLoss = 1 - (
            self.loss_calc_func(
                results["X_foundation"].detach(), results["X_ori_align"]
            ).mean()
        )

        # calculate the loss to back propagate for model updating
        return AlignmentLoss


def relation_alignment_loss(
    masked_embedding: torch.Tensor,
    full_embedding: torch.Tensor,
    differentiable: bool = True,
    eps: float = 1e-8,
):
    """Pairwise relational-geometry alignment between masked and complete embeddings.

    Given embeddings of shape [B, L, D] (L = relation entities, i.e. latent
    tokens along the temporal axis), this builds the normalized Gram (cosine
    relation) matrices

        R_m = Z_m_hat @ Z_m_hat^T,   Z_m_hat = normalize(masked_embedding, p=2, dim=-1)
        R_f = Z_f_hat @ Z_f_hat^T,   Z_f_hat = normalize(full_embedding,  p=2, dim=-1)

    so R[b,i,j] is the cosine relation between latent entity i and entity j of
    sample b. The loss is the off-diagonal squared deviation:

        L_relation = || OffDiag(R_m - R_f) ||_F^2 / n_valid_pairs

    - The diagonal R[i,i]=1 is trivial for normalized embeddings and is excluded.
    - The full/target branch is detached, following the stop-gradient mechanism
      of the original Glocal-IB point alignment (loss-level .detach()).
    - `differentiable=False` computes the value without graph (metric only).

    Returns
    -------
    (loss, L1_discrepancy, L2_discrepancy): torch scalars.
    """
    if differentiable:
        Z_m = torch.nn.functional.normalize(masked_embedding, p=2, dim=-1, eps=eps)
        Z_f = torch.nn.functional.normalize(full_embedding.detach(), p=2, dim=-1, eps=eps)
    else:
        with torch.no_grad():
            Z_m = torch.nn.functional.normalize(masked_embedding, p=2, dim=-1, eps=eps)
            Z_f = torch.nn.functional.normalize(full_embedding, p=2, dim=-1, eps=eps)

    R_m = torch.matmul(Z_m, Z_m.transpose(-1, -2))  # [B, L, L]
    R_f = torch.matmul(Z_f, Z_f.transpose(-1, -2))  # [B, L, L]

    B, L, _ = R_m.shape
    off_diag = (1.0 - torch.eye(L, device=R_m.device, dtype=R_m.dtype)).unsqueeze(0)
    off_diag = off_diag.expand(B, -1, -1)  # [B, L, L]
    n_pairs = off_diag.sum()  # B * L * (L - 1)  (mean over ALL valid pairs in the batch)

    diff = (R_m - R_f) * off_diag
    sq = diff * diff
    loss = sq.sum() / n_pairs

    with torch.no_grad():
        l1 = diff.abs().sum() / n_pairs
        l2 = loss.detach()
    return loss, l1, l2


class MyRelationLoss(nn.Module):
    """Module wrapper of :func:`relation_alignment_loss` (Glocal-IB + Relation).

    relation_axis: "temporal" -> R in [B,T,T] over temporal tokens (axis 1);
                   "channel"  -> R in [B,D,D] over latent channels (axis 2).
    """

    def __init__(self, relation_axis: str = "temporal", eps: float = 1e-8):
        super().__init__()
        assert relation_axis in ("temporal", "channel")
        self.relation_axis = relation_axis
        self.eps = eps

    def forward(self, results, differentiable: bool = True, q: torch.Tensor = None):
        z_m = results["X_obs_p_contras"]
        z_f = results["X_ori_p_contras"]
        if self.relation_axis == "channel":
            # V in [B,D,T]: each latent channel d is a length-T temporal profile.
            # Relations are the pairwise cosine similarities among the D channel
            # profiles -> R in [B,D,D].
            z_m = z_m.transpose(1, 2)
            z_f = z_f.transpose(1, 2)
            if q is not None:
                # Reliability-weighted profiles (RWCR): q in [B,T] is the per-timestep
                # reliability of the reference; profiles are scaled by sqrt(q) BEFORE
                # L2 normalization, so unreliable timesteps contribute less to each
                # channel profile's direction. q[:, None, :] broadcasts over channels.
                z_m = z_m * torch.sqrt(q[:, None, :].clamp(min=0.0))
                z_f = z_f * torch.sqrt(q[:, None, :].clamp(min=0.0))
        loss, l1, l2 = relation_alignment_loss(
            z_m,
            z_f,
            differentiable=differentiable,
            eps=self.eps,
        )
        return {"loss": loss, "L1": l1, "L2": l2}


def compute_global_alignment(
    results: dict,
    align_type: str,
    align_weight: float,
    rel_weight: float = 0.1,
    point_scale: float = 1.0,
    relation_loss_fn: MyRelationLoss = None,
    channel_relation_loss_fn: MyRelationLoss = None,
) -> torch.Tensor:
    """Compute the L_Glo contribution and attach per-term values to `results`.

    Preserves the exact semantics of the original Glocal-IB alignment types:

    - contras_1 / contras_2 / FM_align: unchanged original behavior.
    - temporal_rel (= old point_rel): L_Glo = align_weight * (L_point + rel_weight * L_temporal_relation)
    - channel_rel:                    L_Glo = align_weight * (L_point + rel_weight * L_channel_relation)
    - relation:  L_Glo = align_weight * rel_weight * L_temporal_relation    [old ablation]
    - point_scaled: L_Glo = align_weight * point_scale * L_point            [control]

    Note: none of the main methods is a convex mixture — L_point keeps its
    original coefficient, and the relation term is added on top.
    `rel_weight=0` must reproduce the original objective exactly.
    """
    if relation_loss_fn is None:
        relation_loss_fn = MyRelationLoss(relation_axis="temporal")
    if channel_relation_loss_fn is None:
        channel_relation_loss_fn = MyRelationLoss(relation_axis="channel")

    if align_type == "contras_1":
        results["Point_loss"] = results["Contrastive_loss_v1"]
        term = results["Contrastive_loss_v1"]
    elif align_type == "contras_2":
        results["Point_loss"] = results["Contrastive_loss_v2"]
        term = results["Contrastive_loss_v2"]
    elif align_type == "mg_shared":
        # same loss math as contras_2; the reference embedding was produced
        # with the STUDENT's guidance (core-level shared-guidance forward)
        results["Point_loss"] = results["Contrastive_loss_v2"]
        term = results["Contrastive_loss_v2"]
    elif align_type == "mg_meta":
        term = guidance_weighted_cosine_loss(
            results["X_obs_p_contras"],
            results["X_ori_z_contras"].detach(),
            results["guidance"],
        )
        results["Point_loss"] = term
    elif align_type == "FM_align":
        results["Point_loss"] = results["Alignment_loss"]
        term = results["Alignment_loss"]
    elif align_type == "point_scaled":
        results["Point_loss"] = results["Contrastive_loss_v2"]
        term = results["Contrastive_loss_v2"] * point_scale
    elif align_type in ("point_rel", "temporal_rel"):
        results["Point_loss"] = results["Contrastive_loss_v2"]
        rel = relation_loss_fn(results=results, differentiable=True)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]
        term = results["Contrastive_loss_v2"] + rel_weight * rel["loss"]
    elif align_type == "channel_rel":
        results["Point_loss"] = results["Contrastive_loss_v2"]
        rel = channel_relation_loss_fn(results=results, differentiable=True)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]
        results["relation_axis"] = "channel"
        term = results["Contrastive_loss_v2"] + rel_weight * rel["loss"]
    elif align_type == "relation":
        rel = relation_loss_fn(results=results, differentiable=True)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]
        term = rel_weight * rel["loss"]
    elif align_type == "channel_relation_only":
        rel = channel_relation_loss_fn(results=results, differentiable=True)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]
        results["relation_axis"] = "channel"
        term = rel_weight * rel["loss"]
    elif align_type == "rwcr":
        # Reliability-weighted channel relation: L_point + rel_weight * L_RWCR
        results["Point_loss"] = results["Contrastive_loss_v2"]
        q = results.get("ref_obs_mask", None)
        rel = channel_relation_loss_fn(results=results, differentiable=True, q=q)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]
        results["relation_axis"] = "channel"
        term = results["Contrastive_loss_v2"] + rel_weight * rel["loss"]
    else:
        raise ValueError(f"Unknown align_type: {align_type}")

    # metric-only relation value for loss-scale diagnosis on original types
    if align_type not in ("point_rel", "temporal_rel", "channel_rel", "relation", "channel_relation_only", "rwcr"):
        rel = relation_loss_fn(results=results, differentiable=False)
        results["Relation_loss"] = rel["loss"]
        results["relation_discrepancy_L1"] = rel["L1"]
        results["relation_discrepancy_L2"] = rel["L2"]

    return term * align_weight


def contrastive_v2_value(z_p: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
    """The released contras_2 point loss value:
    1 - mean CosineSimilarity(dim=1)(z_p, z_ref). z_ref must be detached by the caller."""
    sim = torch.nn.CosineSimilarity(eps=1e-8, dim=1)(z_p, z_ref)
    return 1 - sim.mean()


def guidance_weighted_cosine_loss(
    z_p: torch.Tensor,
    z_ref: torch.Tensor,
    guidance: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Guidance-weighted cosine alignment (MetaGlocal-IB, M3).

    w[b,t] = (eps + mean_c guidance[b,t,c]), normalized so mean_t(w) = 1,
    DETACHED (the model must not lower the loss by manipulating w).
    L = 1 - mean_{b,d} cos_w(z_p[b,:,d], z_ref[b,:,d]) with
    cos_w = sum_t w_t z1_t z2_t / sqrt(sum_t w_t z1_t^2 * sum_t w_t z2_t^2 + eps).
    z_ref must be detached by the caller.
    """
    w = (eps + guidance.mean(dim=2)).detach()  # [B, T]
    w = w / (w.mean(dim=1, keepdim=True) + 1e-12)
    num = (w.unsqueeze(-1) * z_p * z_ref).sum(dim=1)  # [B, D]
    den = torch.sqrt(
        (w.unsqueeze(-1) * z_p * z_p).sum(dim=1)
        * (w.unsqueeze(-1) * z_ref * z_ref).sum(dim=1)
        + eps
    )
    return 1 - (num / den).mean()


def compute_gated_reference_alignment(
    results: dict,
    align_type: str,
    align_weight: float,
    tau: float = 0.0,
    gate_prob: float = 0.5,
    missing_rate: float = 0.5,
) -> torch.Tensor:
    """Gradient-Compatible Reference Alignment (GCRA) and its gate ablations.

    L_deg   = Align(P(Z_m_raw), Z_deg)    (released reference; results['Contrastive_loss_v2'])
    L_clean = Align(P(Z_m_raw), Z_clean)  (clean reference; detached)

    GCRA: compute the batch-level gradient-compatibility score

        s = cosine( flatten(dL_task/dZ_m_raw), flatten(dL_clean/dZ_m_raw) )

    where Z_m_raw = X_obs_z_contras (the raw encoder output — the shared
    representation both the task losses and the alignment projection act on;
    note the task losses do NOT flow through the alignment projection, so the
    gradient MUST be taken w.r.t. the raw encoder output, not the projected
    embedding). The gate is

        gamma = 1 if s >= tau else 0        (detached, no second-order gradients)

    and L_global = gamma * L_clean + (1-gamma) * L_deg  (gcra)
    Variants: gcra_nofallback -> L_global = gamma * L_clean
              random_gate      -> gamma ~ Bernoulli(gate_prob) per batch
              missing_rate_gate-> gamma = 1 iff missing_rate >= 0.5
    """
    z_raw = results["X_obs_z_contras"]
    z_p = results["X_obs_p_contras"]
    deg_loss = results["Contrastive_loss_v2"]
    clean_loss = contrastive_v2_value(z_p, results["X_clean_z_contras"].detach())
    task_loss = results["ORT_loss"] + results["MIT_loss"]

    if align_type == "gcra" or align_type == "gcra_nofallback":
        if "grad_cos_clean_override" in results:
            # test-only injection point (never set during training)
            s = results["grad_cos_clean_override"].detach()
        else:
            g_task = torch.autograd.grad(task_loss, z_raw, retain_graph=True, create_graph=False)[0]
            g_clean = torch.autograd.grad(clean_loss, z_raw, retain_graph=True, create_graph=False)[0]
            s = torch.nn.functional.cosine_similarity(
                g_task.flatten(), g_clean.flatten(), dim=0, eps=1e-8
            )
            s = torch.nan_to_num(s.detach(), nan=0.0)  # zero-norm guard
        gamma = (s >= tau).float().detach()
        results["grad_cos_clean"] = s
        results["grad_gate"] = gamma
        if align_type == "gcra":
            term = gamma * clean_loss + (1 - gamma) * deg_loss
        else:  # gcra_nofallback
            term = gamma * clean_loss
    elif align_type == "random_gate":
        gamma = (torch.rand(1, device=z_p.device) < gate_prob).float().detach()
        term = gamma * clean_loss + (1 - gamma) * deg_loss
        results["grad_gate"] = gamma
        results["grad_cos_clean"] = torch.zeros(1, device=z_p.device)
    elif align_type == "missing_rate_gate":
        gamma = (1.0 if missing_rate >= 0.5 else 0.0)
        term = gamma * clean_loss + (1 - gamma) * deg_loss
        results["grad_gate"] = torch.full((1,), gamma, device=z_p.device)
        results["grad_cos_clean"] = torch.zeros(1, device=z_p.device)
    else:
        raise ValueError(f"Unknown gated align_type: {align_type}")

    results["Point_loss"] = term
    results["L_clean_value"] = clean_loss.detach()
    results["L_deg_value"] = deg_loss.detach()
    return term * align_weight
