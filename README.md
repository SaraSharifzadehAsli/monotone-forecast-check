# What does a monotone forecast cost? Gas wells in Pennsylvania

A forecast of a well's production is usually required to decline: it should never rise. This project
asks how much accuracy that rule costs a small neural forecaster, and where the cost comes from.
The setting follows Abraha and Lucet, "Monotone-Constrained Diffusion Models for Long-Horizon
Production Forecasting" (arXiv 2609.22643, 2026): forecast a long horizon from about the first fifth
of a well's life.

## Setup

- **Data:** monthly gas of unconventional wells from the public Pennsylvania DEP production reports
  (`download_pa.py`, January 2017 to December 2023). 1,421 wells started production between July 2017
  and December 2018 and have 60 months of data. 65 wells whose first-year mean is under 5% of the
  median well were left out, since this usually means test gas or a partial start (`prepare.py`).
  1,356 wells remain.
- **Task:** from months 1 to 12, forecast months 13 to 60. Each well is scaled by its mean over
  months 1 to 12, and errors are measured on y = log(1 + gas / first-year mean).
- **Models** (`experiment.py`):
  - `arps`: a hyperbolic decline curve fitted to months 1 to 12, from the peak month on. Monotone.
  - `mlp`: a small PyTorch network (12 inputs, two hidden layers of 64, 48 outputs), trained with
    Adam on squared error, early stopping on a validation set. No constraint.
  - `mlp+pav`: the same forecasts projected onto non-increasing sequences with isotonic regression
    (the pool-adjacent-violators algorithm). This is the closest non-increasing sequence in squared
    error.
  - `mono-net`: a network whose output is a start value minus a running sum of non-negative steps,
    so every forecast declines by construction.
- **Evaluation:** 10 random splits of the wells (70% training, 15% validation, 15% test). All models
  are scored on the same test wells, so differences are paired well by well.

## Results

| Model | Test MSE, mean over 10 splits [min, max] | Median MSE per well | Median error in total gas, months 13 to 60 |
|---|---|---|---|
| `arps` | 0.0367 [0.0257, 0.0550] | 0.0112 | 24.5% |
| `mlp` | 0.0153 [0.0122, 0.0214] | 0.0068 | 14.9% |
| `mlp+pav` | 0.0179 [0.0138, 0.0240] | 0.0068 | 15.0% |
| `mono-net` | 0.0182 [0.0137, 0.0235] | 0.0067 | 14.8% |

- The small network beats the decline curve in every split, and its median error in total gas over
  the four forecast years is 15% against 25%.
- 49% of the unconstrained network's forecasts rise by more than about 1% at least once.
- Making the forecasts monotone raised the mean MSE by 17.5% on average (12.5% to 33.3% across
  splits), with either method. The median well barely changed.
- **The whole cost comes from a few wells** (`analyze_cost.py`, output in `results/cost_breakdown.txt`).
  Ranking test wells by how much their true series rises in months 13 to 60 (a split made after the
  fact, so these wells cannot be picked out at forecast time): on the top 10%, the projection raised
  the MSE by 49%; on the other 90% it lowered it by 0.9%. It lowered the error for 69% of all test
  wells. Small rises are common (37% of forecast months are above the month before); the cost comes
  from the large ones, which a monotone forecast cannot follow.
- **Which wells are kept changes the price.** Keeping only the 942 wells with no zero-production
  month in months 13 to 60, a cleaning rule that like many such rules uses the whole record, the
  projection's cost falls from +17.5% to -0.6%.

So the price of the rule depends on which wells are kept and on whether the mean or the median is
reported. The paper reports a cost of at most 0.5% in MSE for its diffusion model under its own
protocol; this project uses a different model, scale and well selection, so the numbers are not
directly comparable. The paper also lists protocol choices on which its ranking depends; well
selection looks like one more.

## Limitations

- One state, one start window, 1,356 wells, and a small network; no tuning beyond early stopping.
- The 5% first-year filter is a simple rule, and the error scale (log of scaled gas) is one choice
  among several.
- The paper's evaluation artifacts on Zenodo (record 22050261) could not be used: every file in the
  record is zero bytes, and the MD5 checksums Zenodo lists match those empty files.

## Run it

```
python3 -m venv .venv
.venv/bin/pip install torch numpy scipy scikit-learn
.venv/bin/python download_pa.py 2017-01 2023-12   # about 30 minutes; rerun to fill any failed month
.venv/bin/python prepare.py
.venv/bin/python experiment.py --splits 10          # under a minute on a laptop
.venv/bin/python analyze_cost.py --splits 10
```
