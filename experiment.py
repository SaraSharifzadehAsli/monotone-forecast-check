"""Forecast months 13-60 of each well from its first 12 months, with and without a monotone constraint.

Models (all predict y = log(1 + q / s), where s is the well's mean gas over months 1-12):
  arps      hyperbolic decline curve fitted to months 1-12 (from the peak month on); monotone
  mlp       small PyTorch network, 12 inputs -> 48 outputs, no constraint
  mlp+pav   the same forecasts projected onto non-increasing sequences (isotonic regression, PAV)
  mono-net  network whose output is a start value minus a running sum of non-negative steps,
            so every forecast is non-increasing by construction

Each split puts 70% of wells in training, 15% in validation (early stopping), 15% in test.
All models are scored on the same test wells, so differences are paired well by well.
Run:  .venv/bin/python experiment.py --splits 10
"""
import argparse, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.optimize import curve_fit
from sklearn.isotonic import IsotonicRegression

ap = argparse.ArgumentParser(); ap.add_argument("--splits", type=int, default=10); args = ap.parse_args()
torch.set_num_threads(4)

d = np.load("data/wells.npz"); q = d["q"]
s = q[:, :12].mean(1, keepdims=True)
y = np.log1p(q / s)                      # scaled so wells of different size are comparable
X, Y = y[:, :12], y[:, 12:]
n, T = len(y), Y.shape[1]
t_hist, t_fut = np.arange(1, 13), np.arange(13, 61)

def arps(t, qi, di, b):
    return qi / (1 + b * di * t) ** (1 / b)

def fit_arps(i):
    r = q[i, :12] / s[i, 0]; k = int(np.argmax(r)); tt = t_hist[k:] - t_hist[k]; rr = r[k:]
    try:
        p, _ = curve_fit(arps, tt, rr, p0=[rr[0], 0.1, 0.8], bounds=([1e-6, 1e-4, 0.01], [50, 5, 2]), maxfev=5000)
    except Exception:
        p = [rr.mean(), 1e-4, 0.01]
    return np.log1p(arps(t_fut - t_hist[k], *p))

ARPS = np.array([fit_arps(i) for i in range(n)])

class Net(torch.nn.Module):
    def __init__(self, mono):
        super().__init__(); self.mono = mono
        self.f = torch.nn.Sequential(torch.nn.Linear(12, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, T))
        if mono:                          # start with small monthly steps (softplus(-4) = 0.018), not 0.69
            with torch.no_grad():
                self.f[-1].bias[1:].fill_(-4.0)
    def forward(self, x):
        o = self.f(x)
        if not self.mono:
            return o
        steps = torch.nn.functional.softplus(o[:, 1:])
        return torch.cat([o[:, :1], o[:, :1] - torch.cumsum(steps, 1)], 1)

def train(mono, tr, va, seed):
    torch.manual_seed(seed)
    m = Net(mono); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = torch.tensor(X[tr], dtype=torch.float32), torch.tensor(Y[tr], dtype=torch.float32)
    xv, yv = torch.tensor(X[va], dtype=torch.float32), torch.tensor(Y[va], dtype=torch.float32)
    best, state, wait = 1e9, None, 0
    for ep in range(2000):
        m.train(); perm = torch.randperm(len(xt))
        for b in range(0, len(xt), 64):
            j = perm[b:b + 64]; opt.zero_grad()
            loss = ((m(xt[j]) - yt[j]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(xv) - yv) ** 2).mean().item()
        if v < best - 1e-6:
            best, state, wait = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 40:
                break
    m.load_state_dict(state); m.eval()
    return m

def pav(P):
    iso = IsotonicRegression(increasing=False)
    return np.array([iso.fit_transform(np.arange(T), p) for p in P])

def cum_err(i, P):                        # relative error of total gas over months 13-60
    true = q[i, 12:].sum(1); pred = (s[i] * np.expm1(np.clip(P, 0, None))).sum(1)
    return np.abs(pred - true) / true

rows, nonmono, cost = [], [], []
for sp in range(args.splits):
    rng = np.random.default_rng(sp); perm = rng.permutation(n)
    tr, va, te = perm[:int(.7 * n)], perm[int(.7 * n):int(.85 * n)], perm[int(.85 * n):]
    m_mlp, m_mono = train(False, tr, va, sp), train(True, tr, va, sp)
    with torch.no_grad():
        xte = torch.tensor(X[te], dtype=torch.float32)
        P_mlp, P_mono = m_mlp(xte).numpy(), m_mono(xte).numpy()
    P = {"arps": ARPS[te], "mlp": P_mlp, "mlp+pav": pav(P_mlp), "mono-net": P_mono}
    mse = {k: ((v - Y[te]) ** 2).mean(1) for k, v in P.items()}          # per test well
    ce = {k: cum_err(te, v) for k, v in P.items()}
    nonmono.append(np.mean((np.diff(P_mlp, axis=1) > 0.01).any(1)))
    cost.append(mse["mlp+pav"].mean() / mse["mlp"].mean() - 1)
    for k in P:
        rows.append({"split": sp, "model": k, "mse": mse[k].mean(), "median_well_mse": np.median(mse[k]), "median_cum_err": np.median(ce[k]),
                     "mse_minus_mlp": (mse[k] - mse["mlp"]).mean()})
    print(f"split {sp}: " + ", ".join(f"{k} {mse[k].mean():.4f}" for k in P), flush=True)

with open("results/per_split.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

truth_rise = np.mean(np.diff(Y, axis=1) > 1e-6)
lines = [f"# Results ({n} wells, {args.splits} random splits, test = 15% of wells per split)", "",
         "| Model | Test MSE (log scale), mean over splits [min, max] | Median well MSE | Median error in total gas, months 13-60 |", "|---|---|---|---|"]
for k in ["arps", "mlp", "mlp+pav", "mono-net"]:
    m = np.array([r["mse"] for r in rows if r["model"] == k]); c = np.array([r["median_cum_err"] for r in rows if r["model"] == k])
    mw = np.array([r["median_well_mse"] for r in rows if r["model"] == k])
    lines.append(f"| {k} | {m.mean():.4f} [{m.min():.4f}, {m.max():.4f}] | {mw.mean():.4f} | {c.mean():.1%} |")
for k in ["arps", "mlp+pav", "mono-net"]:
    dlt = np.array([r["mse_minus_mlp"] for r in rows if r["model"] == k])
    lines.append(f"\n{k} minus mlp, paired on the same test wells: mean {dlt.mean():+.4f}, worse than mlp in {np.sum(dlt > 0)} of {len(dlt)} splits")
lines += ["", f"Unconstrained mlp forecasts that rise by more than 0.01 (about 1%) at least once: {np.mean(nonmono):.0%} (mean over splits)",
          f"Change in MSE from PAV projection: {np.mean(cost):+.2%} (range {np.min(cost):+.2%} to {np.max(cost):+.2%})",
          f"Months 13-60 where the true value rises from the month before: {truth_rise:.0%}"]
open("results/summary.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
