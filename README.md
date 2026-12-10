# Alzheimer's Trajectory Mapping (TARCC ABC)

Probabilistic forecasting of function (A), behavior (B) and cognition (C) in Alzheimer's disease from irregular
longitudinal visits, with patient-level progression subtypes and a map of how the three domains predict each other.
Built on the Texas Alzheimer's Research and Care Consortium (TARCC) cohort.

> **Data are not included.** TARCC data are available only under a data use agreement. `.gitignore` excludes all
> data, outputs and checkpoints.

## What the model does
- **Inputs:** 328 predictors per visit in 7 categories (demographic, clinical, blood biomarkers, genomic, social,
  caregiver, past ABC scores), with observation masks; 5 static covariates; irregular visit times.
- **Outputs:** probability distributions (beta-binomial) for five bounded scores 1–3 visits ahead: PSMS, IADL
  (function), NPI-Q severity and count (behavior), MMSE (cognition); a progression subtype per patient, assignable
  from the first visit and updated each visit.
- **Architecture:** category tokens → Time2Vec + causal transformer → Gaussian latent state split into
  shared/function/behavior/cognition blocks → subtype-conditioned neural ODE (RK4) with cross-domain coupling →
  per-domain decoders that predict change from the last observed score.

## Results (validation split, 552 patients, mean of 3 seeds)
| | PSMS | IADL | NPI-Q sev | NPI-Q count | MMSE |
|---|---|---|---|---|---|
| CRPS reduction vs probabilistic last-value baseline, next visit | 22% | 34% | 12% | 9% | 19% |
| CRPS reduction, 3 visits ahead (multi-horizon model) | 30% | 45% | 9% | 11% | 36% |
| 90% interval coverage, next visit | 0.96 | 0.94 | 0.93 | 0.93 | 0.94 |

- Three progression subtypes (stable 41%, steady decliner 40%, behavior-escalating 19%) replicate in held-out patients.
- Cognition predicts later function and behavior; behavior predicts neither (two methods, pre-specified rule).
- The test split has not been used yet; it is reserved for one final evaluation.

## Setup
```powershell
uv sync                      # Python 3.12, PyTorch (CUDA 12.8 wheels), pandas, NumPy, SciPy, scikit-learn
uv run pytest -q             # unit tests
```

## Pipeline
```powershell
uv run python scripts\preprocess.py                          # raw TARCC Excel -> data/processed tensors
uv run python scripts\train.py --name RUN [--set key=value]  # train one model (config: configs/default.yaml)
uv run python scripts\seeds.py --name NAME [--set ...]       # 3 seeds, mean/sd
uv run python scripts\evaluate.py --name RUN                 # CRPS, MAE, coverage vs baselines
uv run python scripts\horizons.py --names R1 R2 R3           # 1-3 visit forecasts
uv run python scripts\consensus.py --names R1 R2 R3          # subtypes across seeds
uv run python scripts\all_links.py                           # ABC map (regression + model scramble test)
uv run python scripts\ablations.py --summarize               # ablation table
```

## Repository layout
```
configs/   default.yaml (model + training), feature_map.csv (every variable's category and cleaning rule)
docs/      preprocessing_decisions.md, model_decisions.md, PROJECT_LOG.md (full record and decision log)
scripts/   command-line entry points
src/alzheimers_trajectory_mapping/   package (data, model, training, evaluation, analyses)
tests/     pytest suite
```

## Authors
Sachit Satyal, Jean Gao — Baylor University.
