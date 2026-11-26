# PGD — Privileged Guidance Distillation

Privileged Guidance Distillation (PGD) is a lightweight multivariate time-series
imputation method. It distills the **non-stationary** and **periodic** guidance of
a frozen Meta Guidance (MG) teacher into a lightweight Transformer student through
two *training-only* guidance heads.

At inference the teacher and both heads are discarded, so the deployed model is
just the plain Transformer — the structural guidance is transferred **without
adding any guidance computation at deployment**.

## Method

PGD is a teacher–student distillation framework. A **frozen Meta Guidance (MG)
teacher** is pre-trained first, then a **lightweight Transformer student** distills
the teacher's structural guidance through two training-only heads. The teacher and
heads are discarded at inference, so the deployed model is the plain Transformer.

### Teacher: Meta Guidance (MG)

For each masked input, the MG teacher extracts two complementary structural signals:

- **Non-stationary guidance (NSG)** — a temporal-proximity (trend) weight field,
  produced by a projector over the instance-normalized signal.
- **Periodic guidance (PG)** — a frequency weight field, derived from the top-k FFT
  periods and a learned period projector.

The two signals are fused and used for a guidance-weighted instance normalization,
then fed to the teacher's Transformer encoder (with `2·d_model` channels) for
reconstruction.

### Student

The student is a vanilla Transformer imputation encoder — `SaitsEmbedding` →
`TransformerEncoder` → output projection — with `d_model` hidden channels and no
guidance machinery, so it has a much smaller inference footprint than the teacher.

### Training objective

For `kd_mode="pgd"`:

```
L = L_task + λ_pred · L_pred + λ_guide · (L_NSG + L_PG) / 2
```

- **`L_task`** (task reconstruction) — the student's own ORT + MIT objective,
  computed with MAE over observed positions (ORT) and artificial-missing positions
  (MIT).
- **`L_pred`** (prediction distillation) — MSE between the student's reconstruction
  and the frozen teacher's reconstruction, at the artificially-masked positions.
- **`L_NSG` / `L_PG`** (structural guidance distillation) — MSE between the
  student's guidance heads and the teacher's NSG / PG guidance, with **equal
  weights**.

The two guidance heads are lightweight MLPs `Linear(d_model → 64) → ReLU →
Linear(64 → N)` (with `N` the number of variables) attached to the student's hidden
representation `H_s`. They are **training-only**: they exist solely to transfer
structural knowledge, and are removed before deployment.

For `kd_mode="vanilla_kd"`, only `L_task + λ_pred · L_pred` is used — the
prediction-only distillation baseline that isolates the contribution of the
guidance term.

### Inference

At inference the student runs alone: the teacher and both guidance heads are
discarded. `build_deployment_model` exports the deployment graph, keeping only the
student's encoder + output projection (663,815 parameters for the default
configuration), so no guidance computation is added at deployment.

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
