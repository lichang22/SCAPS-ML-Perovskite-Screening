#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run27_Run22_Combined_Crosscheck_R26_Top20.py
============================================

Purpose
-------
Second-model cross-check BEFORE final SCAPS back-validation.

This script:
1) Reads R26:
   - Top20_By_PCE_For_SCAPS.csv
   - Top20_Diverse_For_SCAPS.csv
2) Takes their union and removes duplicate Candidate_ID rows.
3) Loads the four CV-selected Run22 Combined winner models (Raw24 only).
4) Re-predicts Voc / Jsc / FF / PCE for exactly the same R26 candidates.
5) Compares Run24/R26 predictions with Run22 predictions.
6) Creates an interpretable consensus ranking for choosing SCAPS candidates.

Important scientific interpretation
-----------------------------------
- Run24/R26 side:
    strict unseen-absorber ensemble prediction
    (mean of five strict outer-fold winner models)
- Run22 side:
    random 80/20 Combined winner model, Raw24 only
- Run22 is a CROSS-MODEL CONSISTENCY CHECK, not the final physical validation.
- Final validation is still SCAPS-1D.

Consensus rank rule
-------------------
No arbitrary weighted score is used.

Candidates are sorted by:
1) CrossModel_PCE_Floor = min(Run24_PCE, Run22_PCE), descending
2) |Run24_PCE - Run22_PCE|, ascending
3) Run24 PCE five-fold Std, ascending
4) Run24 direct-vs-implied PCE discrepancy, ascending

This favors candidates that BOTH model systems consider high-performing,
while preferring smaller disagreement and smaller strict-model uncertainty.

Required directory layout
-------------------------
yunxing88/
├── Run22_Run02_Strict_Full_outputs/
│   ├── FINAL_SUMMARY/
│   │   └── RUN22_WINNERS_BY_CV_RMSE.csv
│   └── Combined/
│       └── <Winner>/<Target>/best_model.joblib
│
├── Run26_Balanced_2M_ParamSet_Structure_Screening_outputs/
│   ├── Top20_By_PCE_For_SCAPS.csv
│   └── Top20_Diverse_For_SCAPS.csv
│
└── Run27_Run22_Combined_Crosscheck_R26_Top20.py

Outputs
-------
Run27_Run22_Combined_Crosscheck_R26_Top20_outputs/
├── Run27_Union_Run24_vs_Run22_Comparison.csv
├── Run27_Consensus_Ranked.csv
├── Run27_Top20_By_PCE_Crosscheck.csv
├── Run27_Top20_Diverse_Crosscheck.csv
├── Run27_Agreement_Summary.csv
├── Run27_Run22_Combined_Winner_Model_Manifest.csv
└── Run27_Metadata.json
"""

from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# =============================================================================
# 1. PATHS
# =============================================================================

ROOT = Path.cwd()

RUN22_DIR = ROOT / "Run22_Run02_Strict_Full_outputs"
RUN22_WINNERS_PATH = (
    RUN22_DIR
    / "FINAL_SUMMARY"
    / "RUN22_WINNERS_BY_CV_RMSE.csv"
)

RUN26_DIR = ROOT / "Run26_Balanced_2M_ParamSet_Structure_Screening_outputs"
TOP20_PCE_PATH = RUN26_DIR / "Top20_By_PCE_For_SCAPS.csv"
TOP20_DIVERSE_PATH = RUN26_DIR / "Top20_Diverse_For_SCAPS.csv"

OUTPUT_DIR = ROOT / "Run27_Run22_Combined_Crosscheck_R26_Top20_outputs"


# =============================================================================
# 2. FEATURES / TARGETS
# =============================================================================

FEATURES = [
    "Abs_Thickness_nm", "Abs_Eg_eV", "Abs_Chi_eV", "Abs_Eps_r",
    "Abs_mu_n", "Abs_mu_p", "Abs_log10_NA", "Abs_log10_Nt",
    "ETL_Thickness_nm", "ETL_Eg_eV", "ETL_Chi_eV", "ETL_Eps_r",
    "ETL_mu_n", "ETL_mu_p", "ETL_log10_ND", "ETL_log10_Nt",
    "HTL_Thickness_nm", "HTL_Eg_eV", "HTL_Chi_eV", "HTL_Eps_r",
    "HTL_mu_n", "HTL_mu_p", "HTL_log10_NA", "HTL_log10_Nt",
]

TARGETS = ["Voc", "Jsc", "FF", "PCE"]


# =============================================================================
# 3. HELPERS
# =============================================================================

def need(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"\nMissing required file:\n  {path.resolve()}\n"
            f"Please check that Run22 and Run26 were completed in the current folder."
        )


def package_version(name: str):
    try:
        return metadata.version(name)
    except Exception:
        return "unknown"


def json_safe(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, ensure_ascii=False, indent=2)


def validate_r26(df: pd.DataFrame, label: str):
    required = (
        ["Candidate_ID"]
        + FEATURES
        + [f"{t}_Pred_Mean" for t in TARGETS]
        + [
            "PCE_Pred_Std",
            "PCE_LCB1",
            "PCE_Implied_From_Voc_Jsc_FF",
            "Abs_Delta_PCE_Direct_vs_Implied",
        ]
    )

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")

    if df["Candidate_ID"].duplicated().any():
        dup = df.loc[df["Candidate_ID"].duplicated(), "Candidate_ID"].tolist()
        raise ValueError(f"{label} contains duplicate Candidate_ID values: {dup[:10]}")

    numeric_cols = (
        FEATURES
        + [f"{t}_Pred_Mean" for t in TARGETS]
        + [
            "PCE_Pred_Std",
            "PCE_LCB1",
            "PCE_Implied_From_Voc_Jsc_FF",
            "Abs_Delta_PCE_Direct_vs_Implied",
        ]
    )

    for c in numeric_cols:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.isna().any() or not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: column {c} contains missing/non-finite values.")


def get_run22_combined_winners(winners_raw: pd.DataFrame) -> pd.DataFrame:
    required = {"Dataset", "Target", "Model"}
    if not required.issubset(winners_raw.columns):
        raise ValueError(
            "Run22 winner table must contain columns "
            f"{sorted(required)}; got {list(winners_raw.columns)}"
        )

    combined = winners_raw[
        winners_raw["Dataset"].astype(str).str.strip() == "Combined"
    ].copy()

    rows = []
    for target in TARGETS:
        sub = combined[
            combined["Target"].astype(str).str.strip() == target
        ]

        if len(sub) != 1:
            raise RuntimeError(
                f"Expected exactly one Run22 Combined winner for {target}; "
                f"found {len(sub)}."
            )

        r = sub.iloc[0]
        rows.append({
            "Target": target,
            "Winner": str(r["Model"]),
            "CV_RMSE_Mean": (
                float(r["CV_RMSE_Mean"])
                if "CV_RMSE_Mean" in sub.columns else np.nan
            ),
            "CV_R2_Mean": (
                float(r["CV_R2_Mean"])
                if "CV_R2_Mean" in sub.columns else np.nan
            ),
            "Test_R2": (
                float(r["Test_R2"])
                if "Test_R2" in sub.columns else np.nan
            ),
            "Test_RMSE": (
                float(r["Test_RMSE"])
                if "Test_RMSE" in sub.columns else np.nan
            ),
        })

    return pd.DataFrame(rows)


def agreement_metrics(run24, run22):
    a = np.asarray(run24, dtype=float)
    b = np.asarray(run22, dtype=float)
    d = b - a

    if len(a) >= 2 and np.std(a) > 0 and np.std(b) > 0:
        pearson = float(np.corrcoef(a, b)[0, 1])
        spearman = float(
            pd.Series(a).rank(method="average").corr(
                pd.Series(b).rank(method="average"),
                method="pearson",
            )
        )
    else:
        pearson = np.nan
        spearman = np.nan

    return {
        "Pearson_R": pearson,
        "Spearman_R": spearman,
        "Mean_Run22_Minus_Run24": float(np.mean(d)),
        "MAE_Between_Models": float(np.mean(np.abs(d))),
        "RMSE_Between_Models": float(np.sqrt(np.mean(d ** 2))),
        "Max_Abs_Difference": float(np.max(np.abs(d))),
    }


# =============================================================================
# 4. MAIN
# =============================================================================

def main():
    need(RUN22_WINNERS_PATH)
    need(TOP20_PCE_PATH)
    need(TOP20_DIVERSE_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Read R26 Top20 files.
    # -------------------------------------------------------------------------
    top_pce = pd.read_csv(TOP20_PCE_PATH)
    top_diverse = pd.read_csv(TOP20_DIVERSE_PATH)

    validate_r26(top_pce, "R26 Top20_By_PCE")
    validate_r26(top_diverse, "R26 Top20_Diverse")

    # Preserve source membership before union/dedup.
    pce_ids = set(top_pce["Candidate_ID"].astype(str))
    diverse_ids = set(top_diverse["Candidate_ID"].astype(str))

    union = pd.concat([top_pce, top_diverse], ignore_index=True, sort=False)
    union = union.drop_duplicates(subset=["Candidate_ID"], keep="first").copy()

    union["In_R26_Top20_By_PCE"] = (
        union["Candidate_ID"].astype(str).isin(pce_ids)
    )
    union["In_R26_Top20_Diverse"] = (
        union["Candidate_ID"].astype(str).isin(diverse_ids)
    )

    print("=" * 118)
    print("Run27 - RUN22 COMBINED CROSS-CHECK OF R26 TOP20 CANDIDATES")
    print("=" * 118)
    print(f"R26 Top20_By_PCE rows : {len(top_pce)}")
    print(f"R26 Top20_Diverse rows: {len(top_diverse)}")
    print(f"Overlap between files : {len(pce_ids & diverse_ids)}")
    print(f"Unique union rows      : {len(union)}")
    print(f"Run22 winner table     : {RUN22_WINNERS_PATH.resolve()}")

    # -------------------------------------------------------------------------
    # Load Run22 Combined CV-selected winners.
    # -------------------------------------------------------------------------
    winners_raw = pd.read_csv(RUN22_WINNERS_PATH)
    winners = get_run22_combined_winners(winners_raw)

    print("\nRun22 Combined winners:")
    print(winners.to_string(index=False))

    X = union[FEATURES].astype(float)
    out = union.copy()

    model_manifest = []

    # -------------------------------------------------------------------------
    # Predict with the four Run22 Combined winner models.
    # -------------------------------------------------------------------------
    for _, row in winners.iterrows():
        target = str(row["Target"])
        model_name = str(row["Winner"])

        model_path = (
            RUN22_DIR
            / "Combined"
            / model_name
            / target
            / "best_model.joblib"
        )
        need(model_path)

        model = joblib.load(model_path)
        pred22 = np.asarray(model.predict(X), dtype=float)

        # R26 columns are Run24 strict five-fold ensemble means.
        run24_col = f"{target}_Pred_Mean"

        out[f"Run24_{target}_Pred"] = pd.to_numeric(
            out[run24_col], errors="raise"
        ).astype(float)

        out[f"Run22_{target}_Pred"] = pred22

        out[f"Delta_{target}_Run22_Minus_Run24"] = (
            out[f"Run22_{target}_Pred"]
            - out[f"Run24_{target}_Pred"]
        )

        out[f"Abs_Delta_{target}_Run24_vs_Run22"] = (
            out[f"Delta_{target}_Run22_Minus_Run24"].abs()
        )

        model_manifest.append({
            "Target": target,
            "Run22_Combined_Winner": model_name,
            "Model_Path": str(model_path),
            "Run22_CV_RMSE_Mean": row["CV_RMSE_Mean"],
            "Run22_CV_R2_Mean": row["CV_R2_Mean"],
            "Run22_Test_R2": row["Test_R2"],
            "Run22_Test_RMSE": row["Test_RMSE"],
        })

        print(
            f"[predict] Target={target:<3} | "
            f"Run22 Combined winner={model_name:<12} | "
            f"candidates={len(out)}"
        )

    # -------------------------------------------------------------------------
    # Run22 internal PCE consistency.
    # -------------------------------------------------------------------------
    out["Run22_PCE_Implied_From_Voc_Jsc_FF"] = (
        out["Run22_Voc_Pred"]
        * out["Run22_Jsc_Pred"]
        * out["Run22_FF_Pred"]
        / 100.0
    )

    out["Run22_Delta_PCE_Direct_Minus_Implied"] = (
        out["Run22_PCE_Pred"]
        - out["Run22_PCE_Implied_From_Voc_Jsc_FF"]
    )

    out["Run22_Abs_Delta_PCE_Direct_vs_Implied"] = (
        out["Run22_Delta_PCE_Direct_Minus_Implied"].abs()
    )

    # Preserve Run24/R26 consistency fields with explicit names.
    out["Run24_PCE_Std"] = pd.to_numeric(
        out["PCE_Pred_Std"], errors="raise"
    ).astype(float)

    out["Run24_PCE_LCB1"] = pd.to_numeric(
        out["PCE_LCB1"], errors="raise"
    ).astype(float)

    out["Run24_PCE_Implied_From_Voc_Jsc_FF"] = pd.to_numeric(
        out["PCE_Implied_From_Voc_Jsc_FF"], errors="raise"
    ).astype(float)

    out["Run24_Abs_Delta_PCE_Direct_vs_Implied"] = pd.to_numeric(
        out["Abs_Delta_PCE_Direct_vs_Implied"], errors="raise"
    ).astype(float)

    # -------------------------------------------------------------------------
    # Cross-model PCE consensus variables.
    # -------------------------------------------------------------------------
    out["CrossModel_PCE_Mean"] = (
        out["Run24_PCE_Pred"] + out["Run22_PCE_Pred"]
    ) / 2.0

    # Conservative: both model systems must be high.
    out["CrossModel_PCE_Floor"] = np.minimum(
        out["Run24_PCE_Pred"],
        out["Run22_PCE_Pred"],
    )

    out["CrossModel_PCE_Ceiling"] = np.maximum(
        out["Run24_PCE_Pred"],
        out["Run22_PCE_Pred"],
    )

    out["CrossModel_PCE_Range"] = (
        out["CrossModel_PCE_Ceiling"]
        - out["CrossModel_PCE_Floor"]
    )

    # -------------------------------------------------------------------------
    # Consensus ranking.
    # No arbitrary weighted score.
    # -------------------------------------------------------------------------
    out = out.sort_values(
        by=[
            "CrossModel_PCE_Floor",
            "Abs_Delta_PCE_Run24_vs_Run22",
            "Run24_PCE_Std",
            "Run24_Abs_Delta_PCE_Direct_vs_Implied",
        ],
        ascending=[False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    out["Consensus_Rank"] = np.arange(1, len(out) + 1)

    # -------------------------------------------------------------------------
    # Agreement summary over the unique union.
    # -------------------------------------------------------------------------
    agreement_rows = []
    for target in TARGETS:
        metrics = agreement_metrics(
            out[f"Run24_{target}_Pred"],
            out[f"Run22_{target}_Pred"],
        )
        agreement_rows.append({
            "Target": target,
            "Rows": int(len(out)),
            **metrics,
        })

    agreement = pd.DataFrame(agreement_rows)

    # -------------------------------------------------------------------------
    # Reorder useful comparison columns to the front.
    # -------------------------------------------------------------------------
    identity_cols = [
        c for c in [
            "Consensus_Rank",
            "Rank_By_PCE",
            "Diverse_SCAPS_Rank",
            "Candidate_ID",
            "In_R26_Top20_By_PCE",
            "In_R26_Top20_Diverse",
            "Abs_Material_ID",
            "Abs_ParamSet_ID",
            "Abs_Family",
            "ETL_Material_ID",
            "ETL_ParamSet_ID",
            "HTL_Material_ID",
            "HTL_ParamSet_ID",
        ]
        if c in out.columns
    ]

    compare_cols = []
    for target in TARGETS:
        compare_cols.extend([
            f"Run24_{target}_Pred",
            f"Run22_{target}_Pred",
            f"Delta_{target}_Run22_Minus_Run24",
            f"Abs_Delta_{target}_Run24_vs_Run22",
        ])

    consensus_cols = [
        "CrossModel_PCE_Mean",
        "CrossModel_PCE_Floor",
        "CrossModel_PCE_Ceiling",
        "CrossModel_PCE_Range",
        "Run24_PCE_Std",
        "Run24_PCE_LCB1",
        "Run24_Abs_Delta_PCE_Direct_vs_Implied",
        "Run22_PCE_Implied_From_Voc_Jsc_FF",
        "Run22_Abs_Delta_PCE_Direct_vs_Implied",
    ]

    ordered = []
    for c in identity_cols + compare_cols + consensus_cols + list(out.columns):
        if c in out.columns and c not in ordered:
            ordered.append(c)
    out = out[ordered]

    # -------------------------------------------------------------------------
    # Save outputs.
    # -------------------------------------------------------------------------
    comparison_path = OUTPUT_DIR / "Run27_Union_Run24_vs_Run22_Comparison.csv"
    out.to_csv(comparison_path, index=False)

    consensus_path = OUTPUT_DIR / "Run27_Consensus_Ranked.csv"
    out.sort_values("Consensus_Rank").to_csv(consensus_path, index=False)

    # Preserve the two original R26 subsets, but add Run27 cross-check fields.
    pce_cross = out[
        out["Candidate_ID"].astype(str).isin(pce_ids)
    ].copy()
    if "Rank_By_PCE" in pce_cross.columns:
        pce_cross = pce_cross.sort_values("Rank_By_PCE")
    pce_cross.to_csv(
        OUTPUT_DIR / "Run27_Top20_By_PCE_Crosscheck.csv",
        index=False,
    )

    diverse_cross = out[
        out["Candidate_ID"].astype(str).isin(diverse_ids)
    ].copy()
    if "Diverse_SCAPS_Rank" in diverse_cross.columns:
        diverse_cross = diverse_cross.sort_values("Diverse_SCAPS_Rank")
    diverse_cross.to_csv(
        OUTPUT_DIR / "Run27_Top20_Diverse_Crosscheck.csv",
        index=False,
    )

    agreement.to_csv(
        OUTPUT_DIR / "Run27_Agreement_Summary.csv",
        index=False,
    )

    pd.DataFrame(model_manifest).to_csv(
        OUTPUT_DIR / "Run27_Run22_Combined_Winner_Model_Manifest.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "Run27_Metadata.json",
        {
            "purpose": (
                "Run22 Combined Raw24-only cross-model consistency check "
                "of R26 Top20 candidate sets before SCAPS back-validation."
            ),
            "retraining": False,
            "new_candidate_generation": False,
            "run22_winner_table": str(RUN22_WINNERS_PATH),
            "r26_top20_by_pce": str(TOP20_PCE_PATH),
            "r26_top20_diverse": str(TOP20_DIVERSE_PATH),
            "top20_by_pce_rows": int(len(top_pce)),
            "top20_diverse_rows": int(len(top_diverse)),
            "overlap_rows": int(len(pce_ids & diverse_ids)),
            "unique_union_rows": int(len(out)),
            "features": FEATURES,
            "feature_count": len(FEATURES),
            "run22_model_inputs": "Raw24 only",
            "run24_r26_model_inputs": "Raw24 + Abs_Family one-hot",
            "consensus_rank_rule": [
                "CrossModel_PCE_Floor descending",
                "Abs_Delta_PCE_Run24_vs_Run22 ascending",
                "Run24_PCE_Std ascending",
                "Run24_Abs_Delta_PCE_Direct_vs_Implied ascending",
            ],
            "interpretation": (
                "Run22 is a cross-model consistency check only. "
                "SCAPS-1D remains the final physical validation."
            ),
            "run22_models": model_manifest,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": package_version("joblib"),
            "scikit_learn": package_version("scikit-learn"),
            "xgboost": package_version("xgboost"),
            "lightgbm": package_version("lightgbm"),
            "catboost": package_version("catboost"),
        },
    )

    # -------------------------------------------------------------------------
    # Terminal summary.
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("RUN27 AGREEMENT SUMMARY | Run24/R26 vs Run22 Combined")
    print("=" * 118)
    print(
        agreement.to_string(
            index=False,
            formatters={
                "Pearson_R": lambda x: f"{x:.6f}",
                "Spearman_R": lambda x: f"{x:.6f}",
                "Mean_Run22_Minus_Run24": lambda x: f"{x:.6f}",
                "MAE_Between_Models": lambda x: f"{x:.6f}",
                "RMSE_Between_Models": lambda x: f"{x:.6f}",
                "Max_Abs_Difference": lambda x: f"{x:.6f}",
            },
        )
    )

    display_cols = [
        c for c in [
            "Consensus_Rank",
            "Candidate_ID",
            "Abs_Material_ID",
            "ETL_Material_ID",
            "HTL_Material_ID",
            "Run24_PCE_Pred",
            "Run22_PCE_Pred",
            "Abs_Delta_PCE_Run24_vs_Run22",
            "CrossModel_PCE_Floor",
            "Run24_PCE_Std",
            "Run24_Abs_Delta_PCE_Direct_vs_Implied",
        ]
        if c in out.columns
    ]

    print("\n" + "=" * 118)
    print("TOP CANDIDATES BY CROSS-MODEL CONSENSUS")
    print("=" * 118)
    print(
        out.sort_values("Consensus_Rank")
        .head(20)[display_cols]
        .to_string(index=False)
    )

    print("\n" + "=" * 118)
    print("Run27 finished successfully.")
    print("=" * 118)
    print(f"Outputs: {OUTPUT_DIR.resolve()}")
    print(
        "Interpretation: Run22 agreement is a secondary model cross-check; "
        "final validation must still be performed in SCAPS-1D."
    )


if __name__ == "__main__":
    main()
