# PGD — Privileged Guidance Distillation

Privileged Guidance Distillation (PGD) is a lightweight multivariate time-series
imputation method. It distills the **non-stationary** and **periodic** guidance of
a frozen Meta Guidance (MG) teacher into a lightweight Transformer student through
two *training-only* guidance heads.

At inference the teacher and both heads are discarded, so the deployed model is
just the plain Transformer — the structural guidance is transferred **without
adding any guidance computation at deployment**.

## Method

```
training loss (kd_mode="pgd"):
    L = L_task + λ_pred·L_pred + λ_guide·(L_NSG + L_PG)/2
```

- `L_task` — the student's own ORT + MIT reconstruction objective (MAE).
- `L_pred` — prediction distillation (MSE between student and teacher reconstructions).
- `L_NSG`, `L_PG` — guidance distillation: MSE between the student's two heads and the
  teacher's non-stationary (NSG) and periodic (PG) guidance, with equal weights.

`kd_mode="vanilla_kd"` keeps only `L_task + λ_pred·L_pred` and serves as the
prediction-only distillation baseline.

## Installation

```bash
pip install -r requirements.txt
```

## Quick start

```bash
python train.py --dataset ETTh1 --missing_rate 0.7 --pattern point \
    --kd_mode pgd --lambda_pred 2.0 --lambda_guide 2.0 --epochs 30 --seed 1
```

Outputs the test MSE and MAE at the artificially-missing positions.

### Python API

```python
from pgd import PGD
from pgd.data import get_data, get_train_val_test_data

data, n_features = get_data("ETTh1", missing_rate=0.7, n_steps=96, pattern="point")
train_set, val_set, test_set, test_X_ori, indicating_mask = get_train_val_test_data(data)

model = PGD(kd_mode="pgd", lambda_pred=2.0, lambda_guide=2.0,
            n_features=n_features, epochs=30)
model.fit(train_set, val_set)
imputation = model.impute(test_set)
```

To deploy the distilled student (strip the guidance heads):

```python
from pgd import build_deployment_model
deployed = build_deployment_model(model.wrapper.student_core)
```

## Datasets & missingness

The four Electricity Transformer Temperature (ETT) datasets are loaded through
`benchpots`: ETTh1, ETTh2 (hourly), ETTm1, ETTm2 (15-min), each with 7 variables
and 96-step windows. Synthetic missingness follows `pygrinder`:

- `point` — MCAR (each value masked independently with probability `missing_rate`).
- `block` — contiguous blocks of `n_steps//4` steps.
- `subseq` — contiguous subsequences of `n_steps//4` steps.

## Package structure

```
pgd/
├── model.py        # PGD + PGDWrapper (core method)
├── deployment.py   # build_deployment_model (strip guidance heads)
├── Transformer/    # the lightweight Transformer student
├── MG/             # the Meta Guidance teacher
├── loss.py         # Glocal-IB alignment losses
├── val_mae.py      # validation-MAE training-loop mixin
└── data.py         # ETT data loading + missingness
```

## License

MIT. See [LICENSE](LICENSE).
