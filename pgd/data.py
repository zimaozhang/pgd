"""Data loading and synthetic-missingness generation for the ETT datasets.

Missingness patterns (via pygrinder):
  point  : MCAR — each scalar independently set to NaN with probability `rate`.
  block  : contiguous blocks of `block_len` steps are masked.
  subseq : contiguous subsequences of `seq_len` steps are masked.
"""
import numpy as np
from pygrinder import mcar, calc_missing_rate

from benchpots.datasets import preprocess_ett


def _compat_create_missingness(X, rate, pattern, **kwargs):
    """Compatibility wrapper: the installed pygrinder's block_missing/seq_missing
    require explicit block_len/block_width/seq_len, while benchpots 0.4 calls them
    without those args. Supply documented defaults."""
    n_steps, n_features = X.shape[1], X.shape[2]
    if pattern == "block":
        kwargs.setdefault("block_len", max(1, n_steps // 4))
        kwargs.setdefault("block_width", n_features)
    elif pattern == "subseq":
        kwargs.setdefault("seq_len", max(1, n_steps // 4))
    from pygrinder import mcar, seq_missing, block_missing
    if pattern == "point":
        return mcar(X, rate)
    elif pattern == "subseq":
        return seq_missing(X, rate, **kwargs)
    elif pattern == "block":
        return block_missing(X, factor=rate, **kwargs)
    raise ValueError(pattern)


import benchpots.utils.missingness as _bm
import benchpots.datasets.electricity_transformer_temperature as _bett
_bm.create_missingness = _compat_create_missingness
_bett.create_missingness = _compat_create_missingness


def get_data(dataset: str, missing_rate: float, n_steps: int = 96, pattern: str = "point"):
    """Load an ETT dataset and apply synthetic missingness.

    Args:
        dataset: one of {"ETTh1", "ETTh2", "ETTm1", "ETTm2"}.
        missing_rate: fraction of values masked (in [0, 1)).
        n_steps: window length (default 96).
        pattern: missingness pattern (point / block / subseq).

    Returns:
        (data, n_features). `data` is a dict with keys
        train_X / val_X / test_X (masked) and train_X_ori / val_X_ori / test_X_ori
        (complete ground truth).
    """
    data = preprocess_ett(subset=dataset, rate=missing_rate, n_steps=n_steps, pattern=pattern)
    n_features = data["train_X"].shape[2]
    return data, n_features


def get_train_val_test_data(data: dict):
    """Convert the preprocessed dict into pypots-style train/val/test sets.

    Returns:
        (train_set, val_set, test_set, test_X_ori, indicating_mask)
    """
    train_X, val_X, test_X = data["train_X"], data["val_X"], data["test_X"]
    train_set = {"X": train_X}
    val_set = {"X": val_X, "X_ori": data["val_X_ori"]}
    test_set = {"X": test_X}
    test_X_ori = data["test_X_ori"]
    # indicating_mask marks the artificially-missing positions in the test set
    indicating_mask = np.isnan(test_X) ^ np.isnan(test_X_ori)
    return train_set, val_set, test_set, test_X_ori, indicating_mask
