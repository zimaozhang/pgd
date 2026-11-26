"""
ValMAEMixin: extends the PyPOTS training loop to additionally record the
validation MAE (per epoch) and per-epoch mean values of the point and relation
alignment terms.

Behavior notes (important):
- Model selection (best checkpoint / best_epoch) is UNCHANGED: it still uses
  the validation MSE (the model's `validation_metric`), exactly like upstream.
- The extra recorded values are for analysis only (RULE 2: lambda_rel is
  selected on validation performance, with val MAE as the primary criterion).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from pypots.utils.logging import logger


class ValMAEMixin:
    """Mixin for _MY imputers. Must be listed BEFORE the PyPOTS base class."""

    def _train_model(
        self,
        training_loader: DataLoader,
        val_loader: DataLoader = None,
    ) -> None:
        self.best_model_dict = None

        if self.validation_metric.lower_better:
            self.best_loss = float("inf")
        else:
            self.best_loss = float("-inf")

        self.val_mse_history = []
        self.val_mae_history = []
        self.point_loss_history = []
        self.relation_loss_history = []
        self.relation_disc_L1_history = []
        self.relation_disc_L2_history = []
        self.local_loss_history = []
        self.grad_cos_history = []
        self.conflict_ratio_history = []
        self.clean_selection_history = []
        self.best_val_mae = float("inf")

        try:
            training_step = 0
            for epoch in range(1, self.epochs + 1):
                self.model.train()
                epoch_train_loss_collector = []
                epoch_point_loss_collector = []
                epoch_relation_loss_collector = []
                epoch_relation_L1_collector = []
                epoch_relation_L2_collector = []
                epoch_local_loss_collector = []
                epoch_gradcos_collector = []
                epoch_gate_collector = []
                epoch_wt_collector = []
                epoch_wn_collector = []
                epoch_wp_collector = []
                for idx, data in enumerate(training_loader):
                    training_step += 1
                    inputs = self._assemble_input_for_training(data)

                    with autocast(enabled=self.amp_enabled):
                        self.optimizer.zero_grad()
                        results = self.model.calc_criterion(inputs)
                        loss = results["loss"].sum()
                        loss.backward()
                        self.optimizer.step()
                    epoch_train_loss_collector.append(loss.item())

                    for key, collector in (
                        ("Point_loss", epoch_point_loss_collector),
                        ("Relation_loss", epoch_relation_loss_collector),
                        ("relation_discrepancy_L1", epoch_relation_L1_collector),
                        ("relation_discrepancy_L2", epoch_relation_L2_collector),
                    ):
                        if key in results:
                            collector.append(float(results[key].detach()))

                    if "grad_cos_clean" in results:
                        epoch_gradcos_collector.append(float(results["grad_cos_clean"].detach()))
                    if "w_t_mean" in results:
                        epoch_wt_collector.append(float(results["w_t_mean"].detach()))
                        epoch_wn_collector.append(float(results["w_N_mean"].detach()))
                        epoch_wp_collector.append(float(results["w_P_mean"].detach()))
                    if "grad_gate" in results:
                        epoch_gate_collector.append(float(results["grad_gate"].detach()))
                    if "ORT_loss" in results and "MIT_loss" in results:
                        epoch_local_loss_collector.append(
                            float(results["ORT_loss"].detach())
                            + float(results["MIT_loss"].detach())
                        )

                    # save training loss logs into the tensorboard file for every step if in need
                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(training_step, "training", results)
                # mean training loss of the current epoch
                mean_train_loss = np.mean(epoch_train_loss_collector)
                if epoch_point_loss_collector:
                    self.point_loss_history.append(float(np.mean(epoch_point_loss_collector)))
                if epoch_relation_loss_collector:
                    self.relation_loss_history.append(float(np.mean(epoch_relation_loss_collector)))
                if epoch_relation_L1_collector:
                    self.relation_disc_L1_history.append(float(np.mean(epoch_relation_L1_collector)))
                if epoch_relation_L2_collector:
                    self.relation_disc_L2_history.append(float(np.mean(epoch_relation_L2_collector)))
                if epoch_local_loss_collector:
                    self.local_loss_history.append(float(np.mean(epoch_local_loss_collector)))
                mean_point_loss = float(np.mean(epoch_point_loss_collector)) if epoch_point_loss_collector else float("nan")
                mean_relation_loss = float(np.mean(epoch_relation_loss_collector)) if epoch_relation_loss_collector else float("nan")
                mean_relation_L1 = float(np.mean(epoch_relation_L1_collector)) if epoch_relation_L1_collector else float("nan")
                mean_relation_L2 = float(np.mean(epoch_relation_L2_collector)) if epoch_relation_L2_collector else float("nan")
                mean_local_loss = float(np.mean(epoch_local_loss_collector)) if epoch_local_loss_collector else float("nan")
                mean_grad_cos = float(np.mean(epoch_gradcos_collector)) if epoch_gradcos_collector else float("nan")
                mean_wt = float(np.mean(epoch_wt_collector)) if epoch_wt_collector else float("nan")
                mean_wn = float(np.mean(epoch_wn_collector)) if epoch_wn_collector else float("nan")
                mean_wp = float(np.mean(epoch_wp_collector)) if epoch_wp_collector else float("nan")
                median_grad_cos = float(np.median(epoch_gradcos_collector)) if epoch_gradcos_collector else float("nan")
                conflict_ratio = float(np.mean([x < 0 for x in epoch_gradcos_collector])) if epoch_gradcos_collector else float("nan")
                clean_sel_ratio = float(np.mean(epoch_gate_collector)) if epoch_gate_collector else float("nan")
                if epoch_gradcos_collector:
                    self.grad_cos_history.append(mean_grad_cos)
                    self.conflict_ratio_history.append(conflict_ratio)
                    self.clean_selection_history.append(clean_sel_ratio)

                if val_loader is not None:
                    self.model.eval()
                    val_metric_collector = []
                    val_mae_collector = []
                    with torch.no_grad():
                        for idx, data in enumerate(val_loader):
                            inputs = self._assemble_input_for_validating(data)

                            with autocast(enabled=self.amp_enabled):
                                results = self.model.calc_criterion(inputs)

                            val_metric = results["metric"].sum()
                            val_metric_collector.append(val_metric.detach().item())
                            if "metric_mae" in results:
                                val_mae = results["metric_mae"].sum()
                                val_mae_collector.append(val_mae.detach().item())

                    mean_val_metric = np.mean(val_metric_collector)
                    mean_val_mae = np.mean(val_mae_collector) if val_mae_collector else float("nan")

                    self.val_mse_history.append(float(mean_val_metric))
                    self.val_mae_history.append(float(mean_val_mae))

                    # save validation loss logs into the tensorboard file for every epoch if in need
                    if self.summary_writer is not None:
                        val_metric_dict = {
                            self.validation_metric_name: mean_val_metric,
                        }
                        self._save_log_into_tb_file(epoch, "validating", val_metric_dict)

                    extra = ""
                    if not (mean_grad_cos != mean_grad_cos):  # not NaN
                        extra = (
                            f", grad cos clean: {mean_grad_cos:.4f} (median {median_grad_cos:.4f}), "
                            f"conflict ratio: {conflict_ratio:.3f}, clean-selection: {clean_sel_ratio:.3f}"
                        )
                    if not (mean_wt != mean_wt):
                        extra += f", adv w_t: {mean_wt:.4f}, w_N: {mean_wn:.4f}, w_P: {mean_wp:.4f}"
                    logger.info(
                        f"Epoch {epoch:03d} - "
                        f"training loss ({self.training_loss_name}): {mean_train_loss:.4f}, "
                        f"local loss: {mean_local_loss:.4f}, "
                        f"point loss: {mean_point_loss:.4f}, "
                        f"relation loss: {mean_relation_loss:.6f}, "
                        f"relation disc L1: {mean_relation_L1:.6f}, "
                        f"relation disc L2: {mean_relation_L2:.6f}, "
                        f"validation {self.validation_metric_name}: {mean_val_metric:.4f}, "
                        f"validation MAE: {mean_val_mae:.4f}"
                        + extra
                    )
                    mean_loss = mean_val_metric
                else:
                    logger.info(f"Epoch {epoch:03d} - training loss ({self.training_loss_name}): {mean_train_loss:.4f}")
                    mean_loss = mean_train_loss

                if np.isnan(mean_loss):
                    logger.warning(f"‼️ Got NaN loss in epoch#{epoch}. This may lead to unexpected errors.")

                if (self.validation_metric.lower_better and mean_loss < self.best_loss) or (
                    not self.validation_metric.lower_better and mean_loss > self.best_loss
                ):
                    self.best_epoch = epoch
                    self.best_loss = mean_loss
                    self.best_val_mae = mean_val_mae
                    self.best_model_dict = self.model.state_dict()
                    self.patience = self.original_patience
                else:
                    self.patience -= 1

                # save the model if necessary
                self._auto_save_model_if_necessary(
                    confirm_saving=self.best_epoch == epoch and self.model_saving_strategy == "better",
                    saving_name=f"{self.__class__.__name__}_epoch{epoch}_{self.validation_metric_name}{mean_loss:.4f}",
                )

                if self.patience == 0:
                    logger.info("Exceeded the training patience. Terminating the training procedure...")
                    break

        except KeyboardInterrupt:  # if keyboard interrupt, only warning
            logger.warning("‼️ Training got interrupted by the user. Exist now ...")
        except Exception as e:  # other kind of exception follows below processing
            logger.error(f"❌ Exception: {e}")
            if self.best_model_dict is None:  # if no best model, raise error
                raise RuntimeError(
                    "Training got interrupted. Model was not trained. Please investigate the error printed above."
                )
            else:
                RuntimeWarning(
                    "Training got interrupted. Please investigate the error printed above.\n"
                    "Model got trained and will load the best checkpoint so far for testing.\n"
                    "If you don't want it, please try fit() again."
                )

        if np.isnan(self.best_loss) or self.best_loss.__eq__(float("inf")):
            raise ValueError("Something is wrong.")
