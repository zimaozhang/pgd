"""Train and evaluate PGD on an ETT dataset.

Example:
    python train.py --dataset ETTh1 --missing_rate 0.7 --pattern point \
        --kd_mode pgd --lambda_pred 2.0 --lambda_guide 2.0 --epochs 30 --seed 1
"""
import argparse
import random

import numpy as np
import torch
from pypots.nn.functional import calc_mae, calc_mse

from pgd import PGD
from pgd.data import get_data, get_train_val_test_data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate PGD on an ETT dataset.")
    p.add_argument("--dataset", default="ETTh1",
                   choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    p.add_argument("--missing_rate", type=float, default=0.1)
    p.add_argument("--pattern", default="point", choices=["point", "block", "subseq"])
    p.add_argument("--kd_mode", default="pgd", choices=["pgd", "vanilla_kd"],
                   help="pgd = prediction + structural guidance KD; vanilla_kd = prediction-only KD")
    p.add_argument("--lambda_pred", type=float, default=2.0, help="prediction-KD weight")
    p.add_argument("--lambda_guide", type=float, default=2.0, help="guidance-KD weight")
    p.add_argument("--n_steps", type=int, default=96)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data, n_features = get_data(args.dataset, args.missing_rate, args.n_steps, args.pattern)
    train_set, val_set, test_set, test_X_ori, indicating_mask = get_train_val_test_data(data)

    model = PGD(
        kd_mode=args.kd_mode,
        lambda_pred=args.lambda_pred,
        lambda_guide=args.lambda_guide,
        n_steps=args.n_steps,
        n_features=n_features,
        d_model=args.d_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    model.fit(train_set, val_set)

    imputation = model.impute(test_set)
    mae = calc_mae(imputation, np.nan_to_num(test_X_ori), indicating_mask)
    mse = calc_mse(imputation, np.nan_to_num(test_X_ori), indicating_mask)
    print(f"dataset={args.dataset} missing_rate={args.missing_rate} pattern={args.pattern} "
          f"kd_mode={args.kd_mode} seed={args.seed} | MAE={mae:.4f} MSE={mse:.4f}")


if __name__ == "__main__":
    main()
