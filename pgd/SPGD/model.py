"""
PGD — Privileged Guidance Distillation.

Teacher: a frozen Meta Guidance (MG) Transformer, pre-trained per (dataset, rate)
on the same protocol (best-val checkpoint). Student: a lightweight vanilla
Transformer (transformer_my core, loss_type "1") plus two training-only guidance
heads.

Training loss (kd_mode="pgd"):
    L = L_task + lambda_pred * L_pred + lambda_guide * (L_NSG + L_PG) / 2
where L_task is the student's own ORT+MIT objective (MAE), L_pred is the
prediction-distillation MSE, and L_NSG / L_PG are the MSE between the student's
guidance heads and the teacher's non-stationary / periodic guidance (equal
weights).

kd_mode="vanilla_kd" uses prediction distillation only:
    L = L_task + lambda_pred * L_pred
which serves as the prediction-only distillation baseline.

At inference the student runs alone: the teacher and both guidance heads are
discarded, so deployment cost equals the plain Transformer.
"""
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pypots.imputation.base import BaseNNImputer
from pypots.data.checking import key_in_data_set
from pypots.data.dataset import BaseDataset
from pypots.nn.modules.loss import Criterion, MAE, MSE
from pypots.optim.adam import Adam
from pypots.optim.base import Optimizer

from ..Transformer.core import _TransformerMY
from ..Transformer.data import DatasetForSAITS
from ..MG.model import Transformer_MG_MY
from ..val_mae import ValMAEMixin


class PGDWrapper(nn.Module):
    """Student + two guidance heads + frozen MG teacher, with the PGD loss."""

    def __init__(
        self,
        student_core: _TransformerMY,
        teacher: Transformer_MG_MY,
        n_features: int,
        d_model: int,
        kd_mode: str = "pgd",
        lambda_pred: float = 1.0,
        lambda_guide: float = 0.1,
    ):
        super().__init__()
        assert kd_mode in ("pgd", "vanilla_kd"), f"unknown kd_mode: {kd_mode}"
        self.student_core = student_core
        self.teacher = teacher
        self.kd_mode = kd_mode
        self.lambda_pred = lambda_pred
        self.lambda_guide = lambda_guide
        self.use_guide_kd = kd_mode == "pgd"

        self.head_nsg = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, n_features)
        )
        self.head_pg = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, n_features)
        )

    @torch.no_grad()
    def _teacher_outputs(self, X, missing_mask):
        self.teacher.model.eval()
        # forward_full returns (reconstruction, enc_out, G_NSG, G_PG, G_fused)
        X_hat_t, _, G_N, G_P, _ = self.teacher.model.encoder.forward_full(X, missing_mask)
        return X_hat_t, G_N, G_P

    def forward(self, inputs: dict) -> dict:
        return self.student_core.forward(inputs)

    def eval_forward(self, inputs: dict) -> dict:
        """Inference path: student only (no teacher, no heads)."""
        return self.student_core.forward(inputs)

    def calc_criterion(self, inputs: dict) -> dict:
        sres = self.student_core.forward(inputs)
        X_hat_s = sres["imputed_data"]
        H_s = sres["enc_out"]  # [B, T, d_model]

        X, missing_mask = inputs["X"], inputs["missing_mask"]
        X_ori, indicating = inputs["X_ori"], inputs["indicating_mask"]

        if not self.training:
            # validation: student metric only (teacher never runs at eval)
            recon = sres["reconstruction"]
            results = {"imputed_data": sres["imputed_data"], "enc_out": H_s}
            results["metric"] = self.student_core.validation_metric(
                recon, X_ori, indicating
            )
            results["metric_mae"] = self.student_core._mae_criterion(
                recon, X_ori, indicating
            )
            return results

        # ---- task loss (identical to the student core's own objective) ----
        recon = sres["reconstruction"]
        ORT_loss = self.student_core.ORT_weight * self.student_core.training_loss(
            recon, X, missing_mask
        )
        MIT_loss = self.student_core.MIT_weight * self.student_core.training_loss(
            recon, X_ori, indicating
        )
        task_loss = ORT_loss + MIT_loss

        results = {
            "ORT_loss": ORT_loss,
            "MIT_loss": MIT_loss,
            "imputed_data": sres["imputed_data"],
            "enc_out": H_s,
            "loss": task_loss,
        }

        X_hat_t, G_N, G_P = self._teacher_outputs(X, missing_mask)

        # ---- prediction distillation (MSE on artificial-missing positions) ----
        L_pred = (
            ((X_hat_s - X_hat_t.detach()) ** 2) * indicating
        ).sum(dim=(1, 2)) / (indicating.sum(dim=(1, 2)) + 1e-12)
        L_pred = L_pred.mean()
        results["loss"] = results["loss"] + self.lambda_pred * L_pred
        results["L_SPD"] = L_pred.detach()

        # ---- structural guidance distillation (equal NSG/PG weights) ----
        if self.use_guide_kd:
            G_N_s = self.head_nsg(H_s)
            G_P_s = self.head_pg(H_s)
            L_NSG = ((G_N_s - G_N) ** 2).mean(dim=(1, 2))
            L_PG = ((G_P_s - G_P) ** 2).mean(dim=(1, 2))
            L_SGD = torch.stack([L_NSG, L_PG]).mean()
            results["loss"] = results["loss"] + self.lambda_guide * L_SGD
            results["L_SGD"] = L_SGD.detach()
            results["L_NSG"] = L_NSG.mean().detach()
            results["L_PG"] = L_PG.mean().detach()

        return results


class PGD(ValMAEMixin, BaseNNImputer):
    """Privileged Guidance Distillation: the MG teacher is trained inside fit(),
    then frozen, and the Transformer student is distilled."""

    def __init__(
        self,
        kd_mode: str = "pgd",
        lambda_pred: float = 1.0,
        lambda_guide: float = 0.1,
        n_steps: int = 96,
        n_features: int = 7,
        n_layers: int = 2,
        d_model: int = 256,
        n_heads: int = 4,
        d_k: int = 64,
        d_v: int = 64,
        d_ffn: int = 128,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        mg_k: int = 3,
        mg_r: int = 3,
        batch_size: int = 32,
        epochs: int = 100,
        patience: Optional[int] = None,
        training_loss: Union[Criterion, type] = MAE,
        validation_metric: Union[Criterion, type] = MSE,
        optimizer: Union[Optimizer, type] = Adam,
        num_workers: int = 0,
        device: Optional[Union[str, torch.device, list]] = None,
        saving_path: Optional[str] = None,
        model_saving_strategy: Optional[str] = "best",
        verbose: bool = True,
    ):
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )
        self.n_steps = n_steps
        self.n_features = n_features
        self.kd_mode = kd_mode
        self.lambda_pred = lambda_pred
        self.lambda_guide = lambda_guide
        self.d_model = d_model
        self.teacher = None
        self.wrapper = None
        self._optimizer_cls = optimizer
        self._hp = dict(n_steps=n_steps, n_features=n_features, n_layers=n_layers,
                        d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ffn=d_ffn,
                        dropout=dropout, attn_dropout=attn_dropout, mg_k=mg_k, mg_r=mg_r)

    def _build(self):
        hp = self._hp
        # student: vanilla Transformer core (loss_type "1"), Glocal alignment "contras_2"
        student_core = _TransformerMY(
            loss_type="1",
            loss_weight=[1.0, 1e-6, 1.0],
            align_type="contras_2",
            rel_weight=0.0,
            point_scale=1.0,
            grad_threshold=0.0,
            gate_prob=0.5,
            missing_rate=0.5,
            ref_fidelity="released_code",
            n_layers=hp["n_layers"],
            n_steps=hp["n_steps"],
            n_features=hp["n_features"],
            d_model=hp["d_model"],
            n_heads=hp["n_heads"],
            d_k=hp["d_k"],
            d_v=hp["d_v"],
            d_ffn=hp["d_ffn"],
            dropout=hp["dropout"],
            attn_dropout=hp["attn_dropout"],
            ORT_weight=1,
            MIT_weight=1,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        # teacher: MG Transformer, MG-only objective
        teacher = Transformer_MG_MY(
            loss_type="1",
            loss_weight=[1.0, 1e-6, 1.0],
            align_type="contras_2",
            rel_weight=0.0,
            point_scale=1.0,
            grad_threshold=0.0,
            gate_prob=0.5,
            missing_rate=0.5,
            ref_fidelity="released_code",
            ref_k=0.5,
            n_steps=hp["n_steps"],
            n_features=hp["n_features"],
            n_layers=hp["n_layers"],
            d_model=hp["d_model"],
            n_heads=hp["n_heads"],
            d_k=hp["d_k"],
            d_v=hp["d_v"],
            d_ffn=hp["d_ffn"],
            dropout=hp["dropout"],
            attn_dropout=hp["attn_dropout"],
            mg_k=hp["mg_k"],
            mg_r=hp["mg_r"],
            batch_size=self.batch_size,
            epochs=self.epochs,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
            device=self.device,
        )
        wrapper = PGDWrapper(
            student_core=student_core,
            teacher=teacher,
            n_features=hp["n_features"],
            d_model=hp["d_model"],
            kd_mode=self.kd_mode,
            lambda_pred=self.lambda_pred,
            lambda_guide=self.lambda_guide,
        )
        self.wrapper = wrapper
        self.model = wrapper  # the training loop calls self.model.calc_criterion
        self.teacher = teacher

    def _setup_optimizer(self):
        if not isinstance(self.optimizer, Optimizer):
            self.optimizer = self._optimizer_cls()
        # optimize student + heads only (teacher is frozen)
        import itertools
        params = itertools.chain(
            self.wrapper.student_core.parameters(),
            self.wrapper.head_nsg.parameters(),
            self.wrapper.head_pg.parameters(),
        )
        self.optimizer.init_optimizer(params)

    def fit(self, train_set, val_set=None, file_type="hdf5"):
        self._build()
        self._send_model_to_given_device()
        self._setup_optimizer()

        # ---- train the teacher (same protocol, best-val checkpoint) ----
        self.teacher.model.train()
        training_set_t = DatasetForSAITS(train_set, return_X_ori=False, return_y=False)
        training_loader_t = DataLoader(training_set_t, batch_size=self.batch_size,
                                       shuffle=True, num_workers=self.num_workers)
        val_loader_t = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori'")
            vs = DatasetForSAITS(val_set, return_X_ori=True, return_y=False)
            val_loader_t = DataLoader(vs, batch_size=self.batch_size, shuffle=False,
                                      num_workers=self.num_workers)
        self.teacher._train_model(training_loader_t, val_loader_t)
        self.teacher.model.load_state_dict(self.teacher.best_model_dict)
        self.teacher.model.eval()
        self.teacher.model.requires_grad_(False)
        self.best_model_dict = None

        # ---- train the student with PGD ----
        training_set = DatasetForSAITS(train_set, return_X_ori=False, return_y=False)
        training_loader = DataLoader(training_set, batch_size=self.batch_size,
                                     shuffle=True, num_workers=self.num_workers)
        val_loader = None
        if val_set is not None:
            vs = DatasetForSAITS(val_set, return_X_ori=True, return_y=False)
            val_loader = DataLoader(vs, batch_size=self.batch_size, shuffle=False,
                                    num_workers=self.num_workers)
        self._train_model(training_loader, val_loader)
        self.wrapper.load_state_dict(self.best_model_dict)  # student + heads (teacher frozen)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def _assemble_input_for_training(self, data: list) -> dict:
        indices, X, missing_mask, X_ori, indicating_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": missing_mask, "X_ori": X_ori,
                "indicating_mask": indicating_mask}

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        indices, X, missing_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": missing_mask}

    @torch.no_grad()
    def predict(self, test_set, file_type="hdf5", return_latent_vars: bool = False) -> dict:
        self.wrapper.eval()
        test_set = BaseDataset(test_set, return_X_ori=False, return_X_pred=False,
                               return_y=False, file_type=file_type)
        test_loader = DataLoader(test_set, batch_size=self.batch_size, shuffle=False,
                                 num_workers=self.num_workers)
        imputation_collector, enc_collector = [], []
        for data in test_loader:
            inputs = self._assemble_input_for_testing(data)
            sres = self.wrapper.eval_forward(inputs)
            imputation_collector.append(sres["imputed_data"])
            enc_collector.append(sres["enc_out"])
        result_dict = {"imputation": torch.cat(imputation_collector).cpu().detach().numpy()}
        result_dict["enc_out"] = torch.cat(enc_collector).cpu().detach().numpy()
        return result_dict

    def impute(self, test_set, file_type="hdf5") -> np.ndarray:
        return self.predict(test_set, file_type=file_type)["imputation"]

    def get_all_info(self, data_set, file_type="hdf5"):
        return self.predict(data_set, file_type=file_type)

    def _print_model_size(self):
        if self.wrapper is not None:
            stu = sum(p.numel() for p in self.wrapper.student_core.parameters())
            head = (sum(p.numel() for p in self.wrapper.head_nsg.parameters())
                    + sum(p.numel() for p in self.wrapper.head_pg.parameters()))
            tot = sum(p.numel() for p in self.wrapper.parameters())
            print(f"[PGD] inference params (student): {stu:,} | training-only heads: {head:,} "
                  f"| total incl. frozen teacher: {tot:,}")
