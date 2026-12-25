"""Recompute the back-validation statistics of Table S47 from devices38.csv.

devices38.csv: P1 and P2-L values and predictions from Dataset S8 (Run47),
P2-H values from Table S44. Run: python recheck_backvalidation.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

d = pd.read_csv(Path(__file__).with_name("devices38.csv"))
N = 5000
rng = np.random.default_rng(42)
groups = d.strategies.str.split(";").map(set)
ml = groups.map(lambda s: bool(s & {"Full-data", "Original", "P0", "P1"})).to_numpy()
assert len(d) == 38 and ml.sum() == 25


def interval(x):
    return "[%.2f, %.2f]" % tuple(np.quantile(x, [0.025, 0.975]))


def by_device(x):
    return rng.choice(x, (N, len(x))).mean(axis=1)


def by_absorber(sub, col):
    parts = [g[col].to_numpy() for _, g in sub.groupby("absorber")]
    return np.array([np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))]).mean()
                     for _ in range(N)])


for lab in ["P1", "P2L", "P2H"]:
    y = d["PCE_" + lab].to_numpy()
    diff = y[ml].mean() - y[~ml].mean()
    print(lab, "ML-control %.2f" % diff, "device", interval(by_device(y[ml]) - by_device(y[~ml])),
          "absorber", interval(by_absorber(d[ml], "PCE_" + lab) - by_absorber(d[~ml], "PCE_" + lab)))
    for s in ["Full-data", "Original", "P0", "P1"]:
        x = y[groups.map(lambda g: s in g).to_numpy()]
        print("  %-9s n=%d mean %.2f, minus control %.2f" % (s, len(x), x.mean(), x.mean() - y[~ml].mean()),
              interval(by_device(x) - by_device(y[~ml])))
    a, b = (groups.map(lambda g: s in g).to_numpy() for s in ("P1", "P0"))
    idx = rng.integers(38, size=(N, 38))
    print("  P1 minus P0 strategy %.2f" % (y[a].mean() - y[b].mean()),
          interval([y[i][a[i]].mean() - y[i][b[i]].mean() for i in idx if a[i].any() and b[i].any()]))
    e = {m: d["pred_" + m].to_numpy() - y for m in ["Full-data", "Original", "P0", "P1"]}
    print("  MBE", {m: round(v.mean(), 2) for m, v in e.items()}, "SD", {m: round(v.std(), 2) for m, v in e.items()})
    print("  SD(P1)-SD(Original) %.2f" % (e["P1"].std() - e["Original"].std()),
          interval(e["P1"][idx].std(axis=1) - e["Original"][idx].std(axis=1)))
print("absorber settings, ML:", d[ml].groupby(["log10_NA", "log10_Nt"]).size().to_dict())
print("controls:", d[~ml].groupby(["log10_NA", "log10_Nt"]).size().to_dict())

m = Path(__file__).with_name("P1_matched_1405.csv")
p = pd.read_csv(m)
assert len(p) == 1405
for t in (0, 800, 900):
    q = p[(p.log10_NA == 19) & (p.log10_Nt == 14) & (p.thickness_nm >= t)]
    print("database P1, NA=1e19, Nt=1e14, d>=%d nm: n=%d, absorbers=%d, mean %.2f, absorber-balanced %.2f"
          % (t, len(q), q.absorber.nunique(), q.PCE.mean(), q.groupby("absorber").PCE.mean().mean()))
