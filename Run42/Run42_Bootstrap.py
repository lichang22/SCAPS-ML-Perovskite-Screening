#!/usr/bin/env python3
"""Run42: bootstrap analysis of archived Run36 formal strict devices."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def read_csv(source, name):
    suffix = "Dataset_S6/unified_validation/data/" + name
    if source.is_file():
        with ZipFile(source) as z:
            matches = [n for n in z.namelist() if n.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one archived {name}, found {len(matches)}")
            with z.open(matches[0]) as f:
                return pd.read_csv(f)
    direct = source / name
    if direct.is_file():
        return pd.read_csv(direct)
    matches = [p for p in source.rglob(name) if p.as_posix().endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name}, found {len(matches)}")
    return pd.read_csv(matches[0])

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="S1-S7 ZIP or extracted data directory")
    parser.add_argument("--out", type=Path, default=Path("Run42_outputs"))
    args = parser.parse_args()
    source = args.source
    d = read_csv(source, "Run36_Strict_Primary_Ranking38.csv").sort_values("Run_ID").reset_index(drop=True)
    f = read_csv(source, "Run36_Final_Device_Results52.csv")
    m = read_csv(source, "Run36_Strategy_Membership61.csv")
    archived = read_csv(source, "Run36_Model_Metrics.csv")
    strategy = read_csv(source, "Run36_Strategy_Statistics.csv")
    models = ["R24", "Original", "P0", "P1"]
    ml_groups = set(models)
    control_groups = {"Random", "Rule"}
    B, seed = 2000, 42
    require(len(d) == d.Run_ID.nunique() == d.Candidate_ID.nunique() == 38, "Expected 38 unique formal devices")
    require(len(f) == f.Run_ID.nunique() == f.Candidate_ID.nunique() == 52, "Expected 52 unique devices")
    require(len(m) == 61 and not m.duplicated(["Group", "Run_ID"]).any(), "Unexpected membership records")
    strict = f.loc[f.Primary.eq(True) & f.numerical_curve_pass.eq(True)]
    require(set(strict.Run_ID) == set(d.Run_ID), "Strict formal IDs differ")
    require(strict.Any_flag_strict.eq(False).all(), "Physical flags found in strict sample")
    matched = f.set_index("Run_ID").loc[d.Run_ID]
    require(np.array_equal(matched.Candidate_ID.to_numpy(), d.Candidate_ID.to_numpy()), "Candidate IDs differ")
    pred_cols = [model + "_PCE_Pred_Mean" for model in models]
    for c in ["eta"] + pred_cols:
        require(np.isfinite(d[c]).all() and np.allclose(matched[c], d[c], rtol=0, atol=1e-9), f"Invalid or inconsistent {c}")
    require(np.allclose(matched.PCE_strict, d.eta, rtol=0, atol=1e-9), "Strict PCE mismatch")
    primary_m = m[m.Group.isin(ml_groups | control_groups)]
    require(len(primary_m) == 60 and primary_m.Run_ID.nunique() == 51, "Expected 60 memberships, 51 formal devices")
    require(primary_m.groupby("Group").size().eq(10).all(), "Expected 10 selections per strategy")
    ms = primary_m[primary_m.Run_ID.isin(d.Run_ID)].copy()
    for g, group in ms.groupby("Group"):
        ref = strategy[(strategy["mode"] == "strict") & (strategy.Group == g)].iloc[0]
        require(len(group) == ref.N_assessed and np.isclose(group.eta.mean(), ref.PCE_mean, atol=1e-8), f"Strategy mismatch: {g}")
    a_ids = set(ms.loc[ms.Group.isin(ml_groups), "Run_ID"])
    b_ids = set(ms.loc[ms.Group.isin(control_groups), "Run_ID"])
    require(not a_ids & b_ids and a_ids | b_ids == set(d.Run_ID), "Unexpected cross-group overlap or missing devices")
    require((len(a_ids), len(b_ids)) == (25, 13), "Unexpected unique group counts")
    d["Comparison_group"] = np.where(d.Run_ID.isin(a_ids), "ML", "Control")
    a = d.loc[d.Comparison_group.eq("ML"), "eta"].to_numpy()
    b = d.loc[d.Comparison_group.eq("Control"), "eta"].to_numpy()
    y = d.eta.to_numpy()
    errors = {model: d[model + "_PCE_Pred_Mean"].to_numpy() - y for model in models}
    for model, e in errors.items():
        ref = archived[(archived["mode"] == "strict") & (archived.Model == model)].iloc[0]
        require(np.allclose([np.abs(e).mean(), np.sqrt(np.mean(e**2)), e.mean()],
                            [ref.MAE_pp, ref.RMSE_pp, ref.Bias_pp], rtol=0, atol=1e-8),
                f"Archived model metrics mismatch: {model}")
    rng = np.random.default_rng(seed)
    diff = rng.choice(a, (B, len(a)), replace=True).mean(axis=1) - rng.choice(b, (B, len(b)), replace=True).mean(axis=1)
    e0, e1 = errors["Original"], errors["P1"]
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), (B, len(d)))
    dr = np.sqrt((e1[ix]**2).mean(axis=1)) - np.sqrt((e0[ix]**2).mean(axis=1))
    dm = (e1[ix] - e0[ix]).mean(axis=1)
    rows = []
    for name, point, draws, n1, n2, method in [
        ("ML_minus_Control_mean_PCE", a.mean()-b.mean(), diff, len(a), len(b), "independent within-group device bootstrap"),
        ("P1_minus_Original_RMSE", np.sqrt((e1**2).mean())-np.sqrt((e0**2).mean()), dr, len(d), len(d), "paired device bootstrap"),
        ("P1_minus_Original_MBE", (e1-e0).mean(), dm, len(d), len(d), "paired device bootstrap"),
    ]:
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(dict(contrast=name, estimate_pp=point, CI95_low_pp=lo, CI95_high_pp=hi,
                         excludes_zero=bool(lo>0 or hi<0), N1=n1, N2=n2,
                         resamples=B, seed=seed, method=method))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out/"Run42_Bootstrap_Summary.csv", index=False)
    d.to_csv(args.out/"Run42_Unique_Devices38.csv", index=False)
    pd.DataFrame({"ML_minus_Control_mean_PCE_pp":diff,"P1_minus_Original_RMSE_pp":dr,
                  "P1_minus_Original_MBE_pp":dm}).to_csv(args.out/"Run42_Bootstrap_Replicates.csv",index=False)
    print(f"ML: n={len(a)}, mean={a.mean():.6f}%; Control: n={len(b)}, mean={b.mean():.6f}%")
    print(summary.to_string(index=False))
    print(f"Saved outputs to {args.out}")

if __name__ == "__main__":
    main()
