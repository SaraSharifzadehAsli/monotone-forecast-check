"""Where does the cost of a monotone forecast come from? One split per seed; same models as experiment.py.
Reports how much of the PAV cost (mlp+pav minus mlp, per test well) comes from the wells whose true
months 13-60 rise the most, and the cost when those wells are scored separately.
Run:  .venv/bin/python analyze_cost.py --splits 10
"""
import argparse, sys
import numpy as np, torch
src = open("experiment.py").read().split("rows, nonmono, cost")[0]
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:]]
exec(src)
rise = np.maximum(np.diff(Y, axis=1), 0).sum(1)          # total upward movement of the true series
share10, cost_low, cost_high, frac_better, cost_all, cost_noshut = [], [], [], [], [], []
shut = (q[:, 12:] == 0).any(1)                         # wells with at least one zero month in 13-60
for sp in range(args.splits):
    rng = np.random.default_rng(sp); perm = rng.permutation(n)
    tr, va, te = perm[:int(.7 * n)], perm[int(.7 * n):int(.85 * n)], perm[int(.85 * n):]
    m = train(False, tr, va, sp)
    with torch.no_grad():
        P = m(torch.tensor(X[te], dtype=torch.float32)).numpy()
    d = ((pav(P) - Y[te]) ** 2).mean(1) - ((P - Y[te]) ** 2).mean(1)
    r = rise[te]; top = r >= np.quantile(r, 0.9)
    share10.append(d[top].sum() / d.sum())
    base = ((P - Y[te]) ** 2).mean(1)
    cost_low.append(d[~top].sum() / base[~top].sum()); cost_high.append(d[top].sum() / base[top].sum())
    frac_better.append(np.mean(d < 0))
    cost_all.append(d.sum() / base.sum())
    k = ~shut[te]; cost_noshut.append(d[k].sum() / base[k].sum())
out = [f"share of the PAV cost from the 10% of test wells whose true series rises most (chosen after the fact): {np.mean(share10):.0%}",
       f"PAV cost on the other 90% of wells: {np.mean(cost_low):+.1%} of their MSE; on the top 10%: {np.mean(cost_high):+.1%}",
       f"test wells where PAV lowers the error: {np.mean(frac_better):.0%}",
       f"PAV cost, all test wells: {np.mean(cost_all):+.1%}",
       f"PAV cost, keeping only wells with no zero-production month in 13-60 ({np.sum(~shut)} of {n} wells): {np.mean(cost_noshut):+.1%}"]
open("results/cost_breakdown.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
