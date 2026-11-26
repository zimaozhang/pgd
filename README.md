# PGD — Privileged Guidance Distillation

Privileged Guidance Distillation (PGD) is a lightweight multivariate time-series
imputation method. It distills the **non-stationary** and **periodic** guidance of
a frozen Meta Guidance (MG) teacher into a lightweight Transformer student through
two *training-only* guidance heads.

At inference the teacher and both heads are discarded, so the deployed model is
just the plain Transformer — the structural guidance is transferred **without
adding any guidance computation at deployment**.

## Method

PGD is a teacher–student distillation framework that transfers both reconstruction
knowledge and structural guidance from a pretrained **Meta Guidance (MG)** teacher to
a lightweight **Transformer** student. Privileged guidance is available only during
training; imputation is guidance-free at inference.

### Overview

Given an incomplete multivariate time series `X^m` and its observation mask `M`, a
frozen MG teacher `T` produces a guidance-fused reconstruction together with two
guidance signals:

```
( X̂^T, G_N^T, G_P^T ) = T( X^m, M )                       (1)
```

where `G_N^T` characterizes time-varying temporal structures (non-stationary guidance)
and `G_P^T` captures recurring temporal patterns (periodic guidance). In parallel, a
trainable student `S` built on a standard Transformer backbone processes the same inputs:

```
( X̂^S, H^S ) = S( X^m, M )                                 (2)
```

where `X̂^S` is the student's reconstruction and `H^S` its hidden representation. Instead
of replicating the teacher's guidance architecture, PGD attaches two lightweight
auxiliary heads to `H^S` that predict the teacher's guidance. The student is trained with
three complementary supervision sources: task reconstruction, prediction distillation,
and structural guidance distillation.

### Structural guidance distillation

**Student-side guidance prediction.** Two auxiliary heads `Q_N` and `Q_P` operate on `H^S`:

```
Ĝ_N^S = Q_N( H^S ),   Ĝ_P^S = Q_P( H^S )                   (3, 4)
```

They receive information only from `H^S` and do not feed their predictions back into the
reconstruction pathway — their purpose is to make the student's representation encode the
teacher's structure, not to guide the forward imputation.

**Guidance-level supervision.** Before the loss, the teacher's guidance tensors are
multiplied element-wise by the observation mask `M`, so the targets are zero at unobserved
positions:

```
G̃_N^T = M ⊙ G_N^T,   G̃_P^T = M ⊙ G_P^T
```

The student predictions are *not* masked, and the distillation loss is computed over the
full `[B, T, N]` tensor:

```
L_N = (1/BTN) Σ ( Ĝ_N^S − sg(G̃_N^T) )²                     (5)
L_P = (1/BTN) Σ ( Ĝ_P^S − sg(G̃_P^T) )²                     (6)
```

where `sg(·)` is the stop-gradient (the teacher targets are fixed). At observed positions
the heads reproduce the teacher guidance; at unobserved positions the zero targets pull
the predictions toward zero. The guidance loss is the mean of the two terms:

```
L_guide = (L_N + L_P) / 2                                   (7)
```

### Joint training objective

**Task reconstruction** uses the standard ORT + MIT objectives (MAE):

```
L_task = L_ORT + L_MIT                                     (8)
       = (1/|Ω_obs|) Σ_{Ω_obs} |X̂_i^S − X_i^gt| + (1/|Ω|) Σ_Ω |X̂_i^S − X_i^gt|
```

**Prediction distillation** matches the student reconstruction to the frozen teacher's
reconstruction on the masked entries:

```
L_pred = (1/|Ω|) Σ_Ω ‖ X̂_i^S − sg(X̂_i^T) ‖₂²              (9)
```

The complete PGD objective is:

```
L_PGD = L_task + λ_pred·L_pred + λ_guide·(L_N + L_P)       (10)
```

where `λ_pred` and `λ_guide` control prediction and guidance distillation (the 1/2 in
Eq. 7 is absorbed into `λ_guide`). We use `λ_pred = 2.0`, `λ_guide = 2.0`. Throughout
optimization the MG teacher stays frozen; the student backbone and both heads are
jointly trained.

`kd_mode="vanilla_kd"` drops the guidance term, keeping only `L_task + λ_pred·L_pred`,
and serves as the prediction-only distillation baseline.

### Guidance-free inference

After distillation the teacher and both heads are discarded; the deployed model is the
student backbone alone:

```
X̂ = S( X^m, M )                                            (11)
```

No teacher forward pass or guidance generation is needed at inference. Since the heads
are training-only branches that do not participate in the reconstruction pathway, their
removal leaves the student's forward computation unchanged. `build_deployment_model`
exports this graph (encoder + output projection, 663,815 parameters by default).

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

## Configuration & reproducibility

### Hyperparameters

| Hyperparameter | Value |
|---|---|
| window (`n_steps`) | 96 |
| d_model | 256 |
| n_layers / n_heads | 2 / 4 |
| d_k / d_v / d_ffn | 64 / 64 / 128 |
| dropout | 0.1 |
| batch_size | 32 |
| epochs | 30 |
| optimizer / learning rate | Adam / 0.001 |
| λ_pred / λ_guide | 2.0 / 2.0 |
| mg_k / mg_r (teacher) | 3 / 3 |

The two guidance heads are `Linear(d_model → 64) → ReLU → Linear(64 → N)`, where `N`
is the number of variables (7 for ETT, 21 for Weather).

### Masking

Synthetic missingness is generated by `pygrinder` and applied per split *after*
normalization and windowing:

- **point (MCAR)** — each scalar is independently set to NaN with probability `rate`.
- **block** — contiguous blocks of `n_steps // 4` steps across all variables.
- **subseq** — contiguous subsequences of `n_steps // 4` steps.

The observation mask `M` is 1 at observed entries and 0 at missing entries. Evaluation
uses `indicating_mask = isnan(test_X) XOR isnan(test_X_ori)`, i.e. MSE/MAE are computed
only at artificially-masked positions. The split is chronological (first 14 months
train, next 5 validation, last 5 test), and the z-score scaler is fitted on the training
split only.

### Random initialization

`set_seed(seed)` seeds `random`, `numpy`, and `torch` (CPU + CUDA). The synthetic mask
is drawn from the numpy RNG *after* seeding, so for a fixed (dataset, rate, seed) the
split, windowing, and mask are fully deterministic and reproducible across runs. Pass
`--seed` to `train.py` to reproduce a specific run.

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
