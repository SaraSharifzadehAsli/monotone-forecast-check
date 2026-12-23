# Results (1356 wells, 10 random splits, test = 15% of wells per split)

| Model | Test MSE (log scale), mean over splits [min, max] | Median well MSE | Median error in total gas, months 13-60 |
|---|---|---|---|
| arps | 0.0367 [0.0257, 0.0550] | 0.0112 | 24.5% |
| mlp | 0.0153 [0.0122, 0.0214] | 0.0068 | 14.9% |
| mlp+pav | 0.0179 [0.0138, 0.0240] | 0.0068 | 15.0% |
| mono-net | 0.0182 [0.0137, 0.0235] | 0.0067 | 14.8% |

arps minus mlp, paired on the same test wells: mean +0.0215, worse than mlp in 10 of 10 splits

mlp+pav minus mlp, paired on the same test wells: mean +0.0027, worse than mlp in 10 of 10 splits

mono-net minus mlp, paired on the same test wells: mean +0.0030, worse than mlp in 10 of 10 splits

Unconstrained mlp forecasts that rise by more than 0.01 (about 1%) at least once: 49% (mean over splits)
Change in MSE from PAV projection: +17.50% (range +12.50% to +33.25%)
Months 13-60 where the true value rises from the month before: 37%
