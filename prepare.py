"""Build one monthly gas series per well from the PA DEP monthly reports in data/raw/.

A well "starts" in the first month with gas > 0, provided the permit had no production in the
six months before (so wells already producing in early 2017 are left out). Wells that started
from July 2017 to December 2018 have at least 60 months of data by December 2023.

Output: data/wells.npz with
  q      (n_wells, 60) monthly gas in Mcf, month 1 = first producing month
  permit (n_wells,)    permit numbers
Run:  .venv/bin/python prepare.py
"""
import csv, glob, os
import numpy as np

months = sorted(os.path.basename(p)[:7] for p in glob.glob("data/raw/*.csv"))
idx = {m: i for i, m in enumerate(months)}
assert len(months) == 84, f"expected 84 months (2017-01 to 2023-12), found {len(months)}"

gas = {}
for m in months:
    with open(f"data/raw/{m}.csv") as f:
        for r in csv.DictReader(f):
            try:
                g = float(r["gas_mcf"] or 0)
            except ValueError:
                g = 0.0
            gas.setdefault(r["permit"], np.zeros(84))[idx[m]] += g

H = 60
rows, permits = [], []
for p, s in gas.items():
    nz = np.nonzero(s > 0)[0]
    if len(nz) == 0:
        continue
    start = nz[0]
    if start < 6 or start + H > 84:      # need 6 quiet months before and 60 months after
        continue
    rows.append(s[start:start + H]); permits.append(p)

q = np.array(rows); permits = np.array(permits)
print(f"{len(gas)} permits in the reports; {len(q)} wells started Jul 2017 to Dec 2018 with 60 months")
# A first year far below the typical well usually means test gas or a partial start, not the real
# first year of production; those wells are left out (the count is printed).
first = q[:, :12].mean(1); keep = first >= 0.05 * np.median(first)
print(f"left out {np.sum(~keep)} wells whose first-year mean is under 5% of the median well")
q, permits = q[keep], permits[keep]
print(f"{len(q)} wells used")
print(f"months with zero gas inside the 60: {np.mean(q == 0):.1%}")
np.savez_compressed("data/wells.npz", q=q, permit=permits)
