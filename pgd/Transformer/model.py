"""
transformer_my: vanilla Transformer imputation model with the Glocal-IB
alignment objective (and the Relation Alignment variants).
"""

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from pygrinder import mcar, fill_and_get_mask_torch

from .core import _TransformerMY
from .data import DatasetForSAITS
from pypots.imputation.base import BaseNNImputer
from pypots.data.checking import key_in_data_set
from pypots.data.dataset import BaseDataset
from pypots.nn.modules.loss import Criterion, MAE, MSE
from pypots.optim.adam import Adam
from pypots.optim.base import Optimizer

from ..val_mae import ValMAEMixin


class Transformer_MY(ValMAEMixin, BaseNNImputer):
    """Transformer backbone wrapped with the Glocal-IB objective."""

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
        ORT_weight: int = 1,
        MIT_weight: int = 1,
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
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight

        # set up the model
        self.model = _TransformerMY(
            loss_type=self.loss_type,
            loss_weight=self.loss_weight,
            align_type=self.align_type,
            rel_weight=self.rel_weight,
            point_scale=self.point_scale,
            grad_threshold=self.grad_threshold,
            gate_prob=self.gate_prob,
            missing_rate=self.missing_rate,
            ref_fidelity=self.ref_fidelity,
            n_layers=self.n_layers,
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
            ORT_weight=self.ORT_weight,
            MIT_weight=self.MIT_weight,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self._print_model_size()
        self._send_model_to_given_device()

        # set up the optimizer
        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        sent = list(self._send_data_to_given_device(data))
        if len(sent) == 6:
            indices, X, missing_mask, X_ori, indicating_mask, X_ori_clean = sent
        else:
            indices, X, missing_mask, X_ori, indicating_mask = sent
            X_ori_clean = None

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
            "X_ori": X_ori,
            "indicating_mask": indicating_mask,
        }
        if X_ori_clean is not None:
            inputs["X_ori_clean"] = X_ori_clean

        if (
            self.ref_fidelity in ("proper_degraded", "fixed_mid", "smra_uniform")
            and X_ori_clean is not None
        ):
            rho = self.missing_rate
            if self.ref_fidelity == "proper_degraded":
                r_ref = rho
            elif self.ref_fidelity == "fixed_mid":
                r_ref = 0.5 * rho
            else:  # smra_uniform
                r_ref = torch.rand(1, device=X.device).item() * rho
            X_ref_nan = mcar(X_ori_clean, p=r_ref)
            X_ref, M_ref = fill_and_get_mask_torch(X_ref_nan)  # NaN->0 + real observed mask
            inputs["X_ori"] = X_ref
            inputs["X_ori_mask"] = M_ref

        if (
            self.ref_fidelity in ("proper_degraded_matched", "fixed_mid_matched", "smra_matched", "matched_k")
            and X_ori_clean is not None
        ):
            # SMRA-matched: the reference reveals a subset of the student's
            # rate-missing positions; its missing pattern is always a SUBSET of
            # the student's (mask-channel consistency, see REFERENCE_MASK_AUDIT).
            base_obs = (missing_mask + indicating_mask).clamp(max=1.0)
            base_miss = 1.0 - base_obs  # student's rate-missing positions
            if self.ref_fidelity == "proper_degraded_matched":
                u = 1.0
            elif self.ref_fidelity == "fixed_mid_matched":
                u = 0.5
            elif self.ref_fidelity == "matched_k":
                u = self.ref_k
            else:  # smra_matched
                u = torch.rand(1, device=X.device).item()
            keep_missing = (torch.rand_like(base_miss) < u).float() * base_miss
            M_ref = 1.0 - keep_missing
            inputs["X_ori"] = X_ori_clean * M_ref
            inputs["X_ori_mask"] = M_ref

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        indices, X, missing_mask = self._send_data_to_given_device(data)

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
        }
        return inputs

    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        gcra_mode = (
            self.align_type in ("gcra", "gcra_nofallback", "random_gate", "missing_rate_gate")
            or self.ref_fidelity in ("proper_degraded", "fixed_mid", "smra_uniform", "proper_degraded_matched", "fixed_mid_matched", "smra_matched", "matched_k")
        ) and "X_ori_clean" in train_set
        training_set = DatasetForSAITS(
            train_set, return_X_ori=False, return_y=False, file_type=file_type,
            X_ori_clean=train_set.get("X_ori_clean"),
        )
        training_set.gcra_mode = gcra_mode
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_set = DatasetForSAITS(
                val_set, return_X_ori=True, return_y=False, file_type=file_type
            )
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # Step 2: train the model and freeze it
        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)

        # Step 3: save the model if necessary
        self._auto_save_model_if_necessary(
            confirm_saving=self.model_saving_strategy == "best"
        )

    @torch.no_grad()
    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
        return_latent_vars: bool = False,
    ) -> dict:
        """Make predictions for the input data with the trained model."""
        self.model.eval()
        test_set = BaseDataset(
            test_set,
            return_X_ori=False,
            return_X_pred=False,
            return_y=False,
            file_type=file_type,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        imputation_collector = []
        enc_out_collector = []

        for idx, data in enumerate(test_loader):
            inputs = self._assemble_input_for_testing(data)
            results = self.model.forward(inputs)
            imputation_collector.append(results["imputed_data"])
            enc_out_collector.append(results["X_obs_p_contras"])

        imputation = torch.cat(imputation_collector).cpu().detach().numpy()
        result_dict = {
            "imputation": imputation,
        }
        result_dict["enc_out"] = torch.cat(enc_out_collector).cpu().detach().numpy()

        return result_dict

    def impute(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["imputation"]

    def get_all_info(
        self,
        data_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        result_dict = self.predict(data_set, file_type=file_type)
        return result_dict
