#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run26_Balanced_2M_ParamSet_Structure_Screening.py
==================================================

Paper-final large-scale screening version derived from Run25.

Core design
-----------
1) Read only the corrected Master dataset for material/parameter constraints.
2) Material_ID + ParamSet_ID fixes:
       Eg / Chi / Eps_r / mu_n / mu_p
3) Only these nine device/scan variables may change:
       Abs: Thickness / log10_NA / log10_Nt
       ETL: Thickness / log10_ND / log10_Nt
       HTL: Thickness / log10_NA / log10_Nt
4) Every adjustable value must have occurred for that exact
   Material_ID + ParamSet_ID in Master.
5) Enumerate ALL valid Abs-profile x ETL-profile x HTL-profile triples.
6) Generate EXACTLY 2,000,000 globally unique NEW Raw24 candidates with
   balanced profile-triple coverage.

For the current Master:
    79 Abs profiles x 32 ETL profiles x 41 HTL profiles = 103,648 triples.

Balanced allocation for 2,000,000 candidates:
    base quota = floor(2,000,000 / 103,648) = 19
    extra      = 30,688 triples receive one additional candidate

Therefore, when all triples have enough legal new configurations:
    72,960 triples x 19 candidates
    30,688 triples x 20 candidates
    --------------------------------
    2,000,000 candidates exactly

7) Exact existing Master Raw24 rows are excluded.
8) Candidate Raw24 rows are globally deduplicated, including across
   different Material/ParamSet identifiers that happen to produce the
   same physical Raw24 vector.
9) Load the exact Run24 paper-final fold-specific winner models.
   No model is retrained.
10) Each target is predicted by its five strict outer-fold winner models.
    Mean/std/min/max/range are calculated, together with PCE_LCB1 and
    direct-vs-implied PCE consistency.
11) Full 2M predictions are saved in manageable CSV parts; global Top100
    and SCAPS Top20 lists are maintained exactly without sorting all 2M
    rows in memory at once.

Important
---------
Material IDs and ParamSet IDs are candidate-generation metadata only.
They are NOT ML input features. Model input remains:
    Raw24 + Abs_Family one-hot = 27 features.

Outputs
-------
Run26_Balanced_2M_ParamSet_Structure_Screening_outputs/
    Fixed_Property_Conflicts.csv
    Valid_Abs_Material_ParamSets.csv
    Valid_ETL_Material_ParamSets.csv
    Valid_HTL_Material_ParamSets.csv
    Profile_Triple_Coverage_Audit.csv
    Candidate_Generation_Summary.csv
    All_Candidate_Predictions_Parts/
        All_Candidate_Predictions_Part01.csv
        ...
    Top100_By_PCE.csv
    Top100_Conservative.csv
    Top20_By_PCE_For_SCAPS.csv
    Top20_Diverse_For_SCAPS.csv
    Run26_Metadata.json

Run
---
    cd /home/cxli/yunxing88
    python3 -u Run26_Balanced_2M_ParamSet_Structure_Screening.py
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 0. CONFIG
# ============================================================

MASTER_PATH = Path("SCAPS_ML_Master_Dataset_v1.csv")

FINAL_DIR = Path(
    "Run24_Strict_UnseenMaterial_Paper_Final_outputs"
)

MANIFEST_PATH = (
    FINAL_DIR
    / "Run24_Final_Winner_Model_Manifest.csv"
)

OUTPUT_DIR = Path(
    "Run26_Balanced_2M_ParamSet_Structure_Screening_outputs"
)

FULL_PART_DIR = (
    OUTPUT_DIR
    / "All_Candidate_Predictions_Parts"
)

# Candidate generation is deterministic for this seed + Master.
RANDOM_STATE = 20261115

# Paper-final target requested by the user.
TARGET_CANDIDATES = 2_000_000

# Full results are split into parts. 250k rows keeps each part comfortably
# below Excel's per-sheet row limit, while avoiding too many files.
FULL_OUTPUT_PART_ROWS = 250_000

# Model prediction itself is further batched inside each output part.
PREDICTION_BATCH_SIZE = 50_000

TOP_N = 100
SCAPS_TOP_N = 20
MAX_PER_ABSORBER_IN_DIVERSE_TOP = 2

# How many extra random local codes to draw while filling a 19/20 quota.
LOCAL_DRAW_MULTIPLIER = 6
LOCAL_DRAW_MIN = 64

# If a random fill somehow becomes inefficient, scan the local code space
# deterministically as a guaranteed fallback.
ENABLE_EXHAUSTIVE_LOCAL_FALLBACK = True

# Scientifically conservative: inconsistent fixed-property ParamSets are
# excluded rather than assigned an invented value.
EXCLUDE_CONFLICTING_PARAMSETS = True

TARGETS = [
    "Voc",
    "Jsc",
    "FF",
    "PCE",
]

FAMILY_COL = "Abs_Family"

ABS_ID = "Abs_Material_ID"
ABS_PID = "Abs_ParamSet_ID"
ETL_ID = "ETL_Material_ID"
ETL_PID = "ETL_ParamSet_ID"
HTL_ID = "HTL_Material_ID"
HTL_PID = "HTL_ParamSet_ID"

FAMILY_CATEGORIES = [
    "A3BX",
    "A3BX3",
    "ABX3",
]

ABS_FIXED = [
    "Abs_Eg_eV",
    "Abs_Chi_eV",
    "Abs_Eps_r",
    "Abs_mu_n",
    "Abs_mu_p",
]

ETL_FIXED = [
    "ETL_Eg_eV",
    "ETL_Chi_eV",
    "ETL_Eps_r",
    "ETL_mu_n",
    "ETL_mu_p",
]

HTL_FIXED = [
    "HTL_Eg_eV",
    "HTL_Chi_eV",
    "HTL_Eps_r",
    "HTL_mu_n",
    "HTL_mu_p",
]

ABS_TUNE = [
    "Abs_Thickness_nm",
    "Abs_log10_NA",
    "Abs_log10_Nt",
]

ETL_TUNE = [
    "ETL_Thickness_nm",
    "ETL_log10_ND",
    "ETL_log10_Nt",
]

HTL_TUNE = [
    "HTL_Thickness_nm",
    "HTL_log10_NA",
    "HTL_log10_Nt",
]

RAW24 = [
    "Abs_Thickness_nm",
    "Abs_Eg_eV",
    "Abs_Chi_eV",
    "Abs_Eps_r",
    "Abs_mu_n",
    "Abs_mu_p",
    "Abs_log10_NA",
    "Abs_log10_Nt",

    "ETL_Thickness_nm",
    "ETL_Eg_eV",
    "ETL_Chi_eV",
    "ETL_Eps_r",
    "ETL_mu_n",
    "ETL_mu_p",
    "ETL_log10_ND",
    "ETL_log10_Nt",

    "HTL_Thickness_nm",
    "HTL_Eg_eV",
    "HTL_Chi_eV",
    "HTL_Eps_r",
    "HTL_mu_n",
    "HTL_mu_p",
    "HTL_log10_NA",
    "HTL_log10_Nt",
]

ID_META_COLS = [
    ABS_ID,
    ABS_PID,
    FAMILY_COL,
    ETL_ID,
    ETL_PID,
    HTL_ID,
    HTL_PID,
]

CANDIDATE_META_COLS = [
    "Candidate_ID",
    *ID_META_COLS,
    "Material_Triple_Seen_In_Master",
    "Material_ParamSet_Triple_Seen_In_Master",
    "Candidate_Type",
]


# ============================================================
# 1. GENERAL HELPERS
# ============================================================

def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def need(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path.resolve()}"
        )


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)

    def safe(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, dict):
            return {str(k): safe(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [safe(v) for v in x]
        return x

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            safe(payload),
            f,
            ensure_ascii=False,
            indent=2,
        )


def pid_key(x):
    """Canonical key used only to join Master rows to profile tables."""
    return str(x)


def raw24_digest(row_values) -> int:
    """
    Stable 128-bit internal digest for exact Raw24 deduplication.

    This digest is NOT an ML feature. It is only an efficient set key.
    Using 128 bits makes accidental hash collision astronomically unlikely.
    """
    arr = np.asarray(row_values, dtype="<f8")
    digest = hashlib.blake2b(
        arr.tobytes(),
        digest_size=16,
        person=b"R26_RAW24",
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def master_raw24_digest_set(master: pd.DataFrame):
    arr = master[RAW24].to_numpy(dtype=float, copy=False)
    return {
        raw24_digest(row)
        for row in arr
    }


# ============================================================
# 2. MASTER VALIDATION
# ============================================================

def validate_master(master: pd.DataFrame):
    required = RAW24 + [
        FAMILY_COL,
        ABS_ID,
        ABS_PID,
        ETL_ID,
        ETL_PID,
        HTL_ID,
        HTL_PID,
    ]

    missing = [c for c in required if c not in master.columns]
    if missing:
        raise ValueError(f"Master missing columns: {missing}")

    for c in RAW24:
        x = pd.to_numeric(master[c], errors="coerce")
        if x.isna().any():
            raise ValueError(f"{c} contains missing/non-numeric values.")
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError(f"{c} contains Inf/-Inf.")

    for c in [
        ABS_ID,
        ABS_PID,
        ETL_ID,
        ETL_PID,
        HTL_ID,
        HTL_PID,
        FAMILY_COL,
    ]:
        if master[c].isna().any():
            raise ValueError(f"{c} contains missing values.")

    fam = set(
        master[FAMILY_COL]
        .astype(str)
        .str.strip()
        .unique()
    )
    unknown = fam - set(FAMILY_CATEGORIES)
    if unknown:
        raise ValueError(
            f"Unknown Abs_Family values: {sorted(unknown)}"
        )


# ============================================================
# 3. FIXED-PROPERTY INTEGRITY AUDIT
# ============================================================

def audit_role(
    master,
    role,
    material_col,
    paramset_col,
    fixed_cols,
):
    rows = []
    grouped = master.groupby(
        [material_col, paramset_col],
        sort=True,
        dropna=False,
    )

    for (material, paramset), g in grouped:
        for c in fixed_cols:
            values = g[c].dropna().unique()
            if len(values) > 1:
                rows.append({
                    "Role": role,
                    "Material_ID": str(material),
                    "ParamSet_ID": paramset,
                    "Conflicting_Property": c,
                    "N_Unique": int(len(values)),
                    "Values": "|".join(
                        str(x)
                        for x in sorted(map(float, values))
                    ),
                    "Master_Index_Min_0Based": int(g.index.min()),
                    "Master_Index_Max_0Based": int(g.index.max()),
                    "CSV_Excel_Row_Min_1Based_WithHeader": int(
                        g.index.min() + 2
                    ),
                    "CSV_Excel_Row_Max_1Based_WithHeader": int(
                        g.index.max() + 2
                    ),
                })

    return pd.DataFrame(rows)


def audit_fixed_properties(master):
    parts = [
        audit_role(
            master, "Abs", ABS_ID, ABS_PID, ABS_FIXED
        ),
        audit_role(
            master, "ETL", ETL_ID, ETL_PID, ETL_FIXED
        ),
        audit_role(
            master, "HTL", HTL_ID, HTL_PID, HTL_FIXED
        ),
    ]

    nonempty = [x for x in parts if not x.empty]
    if nonempty:
        return pd.concat(nonempty, ignore_index=True)

    return pd.DataFrame(columns=[
        "Role",
        "Material_ID",
        "ParamSet_ID",
        "Conflicting_Property",
        "N_Unique",
        "Values",
        "Master_Index_Min_0Based",
        "Master_Index_Max_0Based",
        "CSV_Excel_Row_Min_1Based_WithHeader",
        "CSV_Excel_Row_Max_1Based_WithHeader",
    ])


# ============================================================
# 4. MATERIAL + PARAMSET PROFILE TABLES
# ============================================================

def conflict_key_set(conflicts, role):
    sub = conflicts[conflicts["Role"] == role]
    return {
        (str(r["Material_ID"]), pid_key(r["ParamSet_ID"]))
        for _, r in sub.iterrows()
    }


def build_profile_table(
    master,
    role,
    material_col,
    paramset_col,
    fixed_cols,
    tune_cols,
    conflicts,
    family_col=None,
):
    bad_keys = conflict_key_set(conflicts, role)
    rows = []

    grouped = master.groupby(
        [material_col, paramset_col],
        sort=True,
        dropna=False,
    )

    for (material, paramset), g in grouped:
        key = (str(material), pid_key(paramset))
        if EXCLUDE_CONFLICTING_PARAMSETS and key in bad_keys:
            continue

        for c in fixed_cols:
            values = g[c].dropna().unique()
            if len(values) != 1:
                raise RuntimeError(
                    f"{role}: {material}/{paramset} has {len(values)} "
                    f"values for fixed property {c}."
                )

        row = {
            material_col: str(material),
            paramset_col: paramset,
        }

        if family_col is not None:
            fam = (
                g[family_col]
                .astype(str)
                .str.strip()
                .unique()
            )
            if len(fam) != 1:
                raise RuntimeError(
                    f"{role}: {material}/{paramset} maps to multiple families."
                )
            row[family_col] = fam[0]

        for c in fixed_cols:
            row[c] = float(g[c].iloc[0])

        tune_capacity = 1
        for c in tune_cols:
            vals = np.sort(
                g[c].dropna().astype(float).unique()
            )
            if len(vals) == 0:
                raise RuntimeError(
                    f"{role}: {material}/{paramset} has no valid values for {c}."
                )

            row[f"__VALUES__{c}"] = vals
            row[f"N_Allowed_{c}"] = int(len(vals))
            row[f"Allowed_{c}"] = "|".join(str(x) for x in vals)
            tune_capacity *= int(len(vals))

        row["Tunable_Cartesian_Capacity"] = int(tune_capacity)
        rows.append(row)

    return pd.DataFrame(rows)


def public_profile_table(profiles):
    return profiles[
        [c for c in profiles.columns if not c.startswith("__VALUES__")]
    ].copy()


def build_role_meta(
    profiles,
    material_col,
    paramset_col,
    fixed_cols,
    tune_cols,
    family_col=None,
):
    metas = []
    key_to_index = {}

    for i, row in profiles.reset_index(drop=True).iterrows():
        values = [
            np.asarray(row[f"__VALUES__{c}"], dtype=float)
            for c in tune_cols
        ]
        dims = tuple(int(len(v)) for v in values)
        capacity = int(np.prod(dims, dtype=np.int64))

        meta = {
            "index": int(i),
            "material": str(row[material_col]),
            "paramset": row[paramset_col],
            "fixed": np.asarray(
                [float(row[c]) for c in fixed_cols],
                dtype=float,
            ),
            "values": values,
            "dims": dims,
            "capacity": capacity,
        }

        if family_col is not None:
            meta["family"] = str(row[family_col]).strip()

        metas.append(meta)
        key_to_index[
            (str(row[material_col]), pid_key(row[paramset_col]))
        ] = int(i)

    return metas, key_to_index


# ============================================================
# 5. BALANCED 2M QUOTA DESIGN
# ============================================================

def make_balanced_quota(n_triples, target, rng):
    if n_triples <= 0:
        raise ValueError("n_triples must be positive.")
    if target < n_triples:
        raise ValueError(
            "TARGET_CANDIDATES is smaller than profile-triple count; "
            "full coverage would be impossible."
        )

    base = target // n_triples
    extra = target % n_triples

    quota = np.full(n_triples, base, dtype=np.int16)

    if extra > 0:
        extra_idx = rng.choice(
            n_triples,
            size=extra,
            replace=False,
        )
        quota[extra_idx] += 1
    else:
        extra_idx = np.empty(0, dtype=np.int64)

    if int(quota.sum()) != int(target):
        raise RuntimeError("Balanced quota does not sum to target.")

    return quota, int(base), int(extra), extra_idx


# ============================================================
# 6. LOCAL CONFIGURATION DECODING
# ============================================================

def decode_role_codes(codes, meta):
    """Decode role-local mixed-radix codes into its three tunable values."""
    codes = np.asarray(codes, dtype=np.int64)
    d0, d1, d2 = meta["dims"]

    i2 = codes % d2
    t = codes // d2
    i1 = t % d1
    i0 = t // d1

    v0, v1, v2 = meta["values"]
    return (
        v0[i0],
        v1[i1],
        v2[i2],
    )


def raw24_matrix_from_full_codes(full_codes, a, e, h):
    """
    Decode full local configuration codes into exact Raw24 rows.

    Full code radix:
        Abs-tune-code x ETL-tune-code x HTL-tune-code
    """
    full_codes = np.asarray(full_codes, dtype=np.int64)

    hcap = int(h["capacity"])
    ecap = int(e["capacity"])

    hcode = full_codes % hcap
    t = full_codes // hcap
    ecode = t % ecap
    acode = t // ecap

    a0, a1, a2 = decode_role_codes(acode, a)
    e0, e1, e2 = decode_role_codes(ecode, e)
    h0, h1, h2 = decode_role_codes(hcode, h)

    n = len(full_codes)
    mat = np.empty((n, 24), dtype=float)

    # Abs Raw8
    mat[:, 0] = a0
    mat[:, 1:6] = a["fixed"][None, :]
    mat[:, 6] = a1
    mat[:, 7] = a2

    # ETL Raw8
    mat[:, 8] = e0
    mat[:, 9:14] = e["fixed"][None, :]
    mat[:, 14] = e1
    mat[:, 15] = e2

    # HTL Raw8
    mat[:, 16] = h0
    mat[:, 17:22] = h["fixed"][None, :]
    mat[:, 22] = h1
    mat[:, 23] = h2

    return mat


# ============================================================
# 7. PROFILE-TRIPLE SAMPLING WITH GLOBAL RAW24 DEDUP
# ============================================================

def sample_profile_triple(
    rng,
    a,
    e,
    h,
    quota,
    master_hashes,
    accepted_hashes,
):
    """
    Generate exactly `quota` globally unique NEW Raw24 rows for one
    Abs-profile x ETL-profile x HTL-profile triple.
    """
    total_capacity = int(
        a["capacity"]
        * e["capacity"]
        * h["capacity"]
    )

    if total_capacity < quota:
        raise RuntimeError(
            "Profile triple has fewer theoretical configurations than quota: "
            f"capacity={total_capacity}, quota={quota}."
        )

    tried_codes = set()
    accepted_rows = []

    rejected_master = 0
    rejected_global_duplicate = 0
    random_draws = 0

    while len(accepted_rows) < quota:
        remaining = quota - len(accepted_rows)
        available_untried = total_capacity - len(tried_codes)

        if available_untried <= 0:
            break

        draw_n = min(
            available_untried,
            max(
                LOCAL_DRAW_MIN,
                remaining * LOCAL_DRAW_MULTIPLIER,
            ),
        )

        draws = rng.integers(
            0,
            total_capacity,
            size=draw_n,
            dtype=np.int64,
        )
        random_draws += int(draw_n)

        new_codes = []
        for x in draws:
            code = int(x)
            if code in tried_codes:
                continue
            tried_codes.add(code)
            new_codes.append(code)

        if not new_codes:
            continue

        mat = raw24_matrix_from_full_codes(
            np.asarray(new_codes, dtype=np.int64),
            a,
            e,
            h,
        )

        for row in mat:
            digest = raw24_digest(row)

            if digest in master_hashes:
                rejected_master += 1
                continue

            if digest in accepted_hashes:
                rejected_global_duplicate += 1
                continue

            accepted_hashes.add(digest)
            accepted_rows.append(row.copy())

            if len(accepted_rows) >= quota:
                break

        # With quota only 19/20 and current minimum theoretical capacity
        # much larger, this loop normally finishes immediately.

    # Guaranteed fallback: deterministic scan of the remaining local space.
    if (
        len(accepted_rows) < quota
        and ENABLE_EXHAUSTIVE_LOCAL_FALLBACK
    ):
        for code in range(total_capacity):
            if code in tried_codes:
                continue
            tried_codes.add(code)

            row = raw24_matrix_from_full_codes(
                np.asarray([code], dtype=np.int64),
                a,
                e,
                h,
            )[0]

            digest = raw24_digest(row)
            if digest in master_hashes:
                rejected_master += 1
                continue
            if digest in accepted_hashes:
                rejected_global_duplicate += 1
                continue

            accepted_hashes.add(digest)
            accepted_rows.append(row.copy())

            if len(accepted_rows) >= quota:
                break

    if len(accepted_rows) != quota:
        raise RuntimeError(
            "Could not satisfy balanced quota for a profile triple after "
            "exhausting its legal local configuration space. "
            f"Generated={len(accepted_rows)}, quota={quota}, "
            f"capacity={total_capacity}."
        )

    return (
        np.vstack(accepted_rows),
        {
            "Theoretical_Config_Space": total_capacity,
            "Random_Draws": int(random_draws),
            "Unique_Local_Codes_Tried": int(len(tried_codes)),
            "Rejected_Exact_Master_Raw24": int(rejected_master),
            "Rejected_Global_Raw24_Duplicate": int(
                rejected_global_duplicate
            ),
        },
    )


# ============================================================
# 8. BUILD 27 MODEL FEATURES
# ============================================================

def build_features(df):
    x_num = df[RAW24].apply(pd.to_numeric, errors="coerce")

    if x_num.isna().any().any():
        bad = x_num.columns[x_num.isna().any()].tolist()
        raise ValueError(f"Non-numeric/missing Raw24: {bad}")

    fam_text = df[FAMILY_COL].astype(str).str.strip()
    unknown = set(fam_text.unique()) - set(FAMILY_CATEGORIES)
    if unknown:
        raise ValueError(
            f"Unknown Abs_Family values: {sorted(unknown)}"
        )

    family = pd.Categorical(
        fam_text,
        categories=FAMILY_CATEGORIES,
        ordered=False,
    )

    family_df = pd.get_dummies(
        family,
        prefix=FAMILY_COL,
        dtype=np.int8,
    )

    expected = [
        f"{FAMILY_COL}_{x}"
        for x in FAMILY_CATEGORIES
    ]

    family_df = family_df.reindex(
        columns=expected,
        fill_value=0,
    )
    family_df.index = df.index

    X = pd.concat(
        [x_num.astype(float), family_df],
        axis=1,
    )

    if X.shape[1] != 27:
        raise RuntimeError(
            f"Expected 27 features, got {X.shape[1]}."
        )

    return X


# ============================================================
# 9. LOAD RUN24 WINNER MODELS
# ============================================================

def load_manifest():
    need(MANIFEST_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    required = ["Target", "Winner", "Outer_Fold", "Model_Path"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise ValueError(
            f"Run24 manifest missing columns: {missing}"
        )

    for target in TARGETS:
        sub = manifest[manifest["Target"] == target]
        if len(sub) != 5:
            raise RuntimeError(
                f"Expected five final models for {target}, got {len(sub)}."
            )

    return manifest


def resolve_model_path(raw_path):
    p = Path(str(raw_path))
    if p.exists():
        return p

    p2 = Path.cwd() / p
    if p2.exists():
        return p2

    raise FileNotFoundError(
        f"Cannot find Run24 final model: {raw_path}"
    )


def load_model_bundle(manifest):
    bundle = {}

    print("\nLoading Run24 paper-final winner models...")

    for target in TARGETS:
        sub = (
            manifest[manifest["Target"] == target]
            .sort_values("Outer_Fold")
        )

        winners = sub["Winner"].astype(str).unique()
        if len(winners) != 1:
            raise RuntimeError(
                f"Multiple winner names for {target}: {winners}"
            )

        winner = winners[0]
        models = []

        for _, row in sub.iterrows():
            fold = int(row["Outer_Fold"])
            model_path = resolve_model_path(row["Model_Path"])
            model = joblib.load(model_path)
            models.append((fold, model))

        bundle[target] = {
            "winner": winner,
            "models": models,
        }

        print(
            f"  {target}: Winner={winner} | fold models={len(models)}"
        )

    return bundle


def predict_batched(model, X):
    out = np.empty(len(X), dtype=float)

    for start in range(0, len(X), PREDICTION_BATCH_SIZE):
        stop = min(start + PREDICTION_BATCH_SIZE, len(X))
        out[start:stop] = np.asarray(
            model.predict(X.iloc[start:stop]),
            dtype=float,
        )

    return out


def predict_chunk(candidates, model_bundle):
    X = build_features(candidates)
    out = candidates.copy()

    for target in TARGETS:
        info = model_bundle[target]
        winner = info["winner"]

        print(
            f"    [predict] Target={target} | Winner={winner}"
        )

        fold_preds = []

        for fold, model in info["models"]:
            pred = predict_batched(model, X)
            fold_preds.append(pred)

            # Retain fold predictions in the split full-output files for
            # complete traceability. They are not used as ML inputs.
            out[f"{target}_Fold{fold}"] = pred

            print(
                f"      fold={fold} -> {len(pred):,} candidates"
            )

        matrix = np.column_stack(fold_preds)

        out[f"{target}_Pred_Mean"] = matrix.mean(axis=1)
        out[f"{target}_Pred_Std"] = matrix.std(axis=1, ddof=1)
        out[f"{target}_Pred_Min"] = matrix.min(axis=1)
        out[f"{target}_Pred_Max"] = matrix.max(axis=1)
        out[f"{target}_Pred_Range"] = (
            out[f"{target}_Pred_Max"]
            - out[f"{target}_Pred_Min"]
        )

    out["PCE_Implied_From_Voc_Jsc_FF"] = (
        out["Voc_Pred_Mean"]
        * out["Jsc_Pred_Mean"]
        * out["FF_Pred_Mean"]
        / 100.0
    )

    out["Delta_PCE_Direct_Minus_Implied"] = (
        out["PCE_Pred_Mean"]
        - out["PCE_Implied_From_Voc_Jsc_FF"]
    )

    out["Abs_Delta_PCE_Direct_vs_Implied"] = (
        out["Delta_PCE_Direct_Minus_Implied"].abs()
    )

    out["PCE_LCB1"] = (
        out["PCE_Pred_Mean"]
        - out["PCE_Pred_Std"]
    )

    out["Physical_Prediction_Sanity"] = (
        (out["Voc_Pred_Mean"] > 0)
        & (out["Jsc_Pred_Mean"] > 0)
        & (out["FF_Pred_Mean"] > 0)
        & (out["FF_Pred_Mean"] <= 100)
        & (out["PCE_Pred_Mean"] > 0)
    )

    return out


# ============================================================
# 10. EXACT STREAMING TOP-K POOLS
# ============================================================

def sort_by_pce(df):
    return df.sort_values(
        [
            "PCE_Pred_Mean",
            "PCE_Pred_Std",
            "Abs_Delta_PCE_Direct_vs_Implied",
        ],
        ascending=[False, True, True],
    )


def sort_conservative(df):
    return df.sort_values(
        [
            "PCE_LCB1",
            "PCE_Pred_Mean",
            "Abs_Delta_PCE_Direct_vs_Implied",
        ],
        ascending=[False, False, True],
    )


def update_top_pool(current, valid_chunk, n, conservative=False):
    if valid_chunk.empty:
        return current

    local = (
        sort_conservative(valid_chunk)
        if conservative
        else sort_by_pce(valid_chunk)
    ).head(n)

    if current is None or current.empty:
        combined = local.copy()
    else:
        combined = pd.concat(
            [current, local],
            ignore_index=True,
        )

    ranked = (
        sort_conservative(combined)
        if conservative
        else sort_by_pce(combined)
    )

    return ranked.head(n).reset_index(drop=True)


def update_diverse_pool(current, valid_chunk):
    """
    Keep the exact best MAX_PER_ABSORBER rows for every absorber seen so far.
    This is sufficient to obtain the final globally ranked diverse Top20.
    """
    if valid_chunk.empty:
        return current

    local = (
        sort_by_pce(valid_chunk)
        .groupby(ABS_ID, sort=False, group_keys=False)
        .head(MAX_PER_ABSORBER_IN_DIVERSE_TOP)
    )

    if current is None or current.empty:
        combined = local.copy()
    else:
        combined = pd.concat(
            [current, local],
            ignore_index=True,
        )

    out = (
        sort_by_pce(combined)
        .groupby(ABS_ID, sort=False, group_keys=False)
        .head(MAX_PER_ABSORBER_IN_DIVERSE_TOP)
        .reset_index(drop=True)
    )

    return out


# ============================================================
# 11. BUFFER / CHUNK HELPERS
# ============================================================

def new_buffer():
    cols = [
        ABS_ID,
        ABS_PID,
        FAMILY_COL,
        ETL_ID,
        ETL_PID,
        HTL_ID,
        HTL_PID,
        *RAW24,
        "Material_Triple_Seen_In_Master",
        "Material_ParamSet_Triple_Seen_In_Master",
        "Candidate_Type",
    ]
    return {c: [] for c in cols}


def buffer_size(buffer):
    return len(buffer[ABS_ID])


def append_block_to_buffer(
    buffer,
    raw24_mat,
    a,
    e,
    h,
    material_seen,
    paramset_seen,
):
    n = len(raw24_mat)

    buffer[ABS_ID].extend([a["material"]] * n)
    buffer[ABS_PID].extend([a["paramset"]] * n)
    buffer[FAMILY_COL].extend([a["family"]] * n)

    buffer[ETL_ID].extend([e["material"]] * n)
    buffer[ETL_PID].extend([e["paramset"]] * n)

    buffer[HTL_ID].extend([h["material"]] * n)
    buffer[HTL_PID].extend([h["paramset"]] * n)

    for j, c in enumerate(RAW24):
        buffer[c].extend(raw24_mat[:, j].tolist())

    buffer["Material_Triple_Seen_In_Master"].extend(
        [bool(material_seen)] * n
    )
    buffer["Material_ParamSet_Triple_Seen_In_Master"].extend(
        [bool(paramset_seen)] * n
    )

    if not material_seen:
        ctype = "NEW_material_combination_from_existing_materials"
    elif not paramset_seen:
        ctype = "Existing_material_combo__NEW_ParamSet_combination"
    else:
        ctype = (
            "Existing_material_and_ParamSet_combo__"
            "NEW_allowed_parameter_configuration"
        )

    buffer["Candidate_Type"].extend([ctype] * n)


def buffer_to_dataframe(buffer, start_candidate_number):
    df = pd.DataFrame(buffer)
    n = len(df)

    ids = [
        f"R26_CAND_{i:07d}"
        for i in range(
            start_candidate_number,
            start_candidate_number + n,
        )
    ]

    df.insert(0, "Candidate_ID", ids)
    return df


# ============================================================
# 12. MAIN BALANCED GENERATION + SCREENING
# ============================================================

def main():
    need(MASTER_PATH)
    need(MANIFEST_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FULL_PART_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(MASTER_PATH).reset_index(drop=True)
    validate_master(master)

    master[FAMILY_COL] = (
        master[FAMILY_COL]
        .astype(str)
        .str.strip()
    )

    for c in [ABS_ID, ETL_ID, HTL_ID]:
        master[c] = master[c].astype(str)

    print("=" * 120)
    print("Run26 - BALANCED 2,000,000 ParamSet-Constrained Structure Screening")
    print("=" * 120)
    print(f"Started: {now_text()}")
    print(f"Master: {MASTER_PATH.resolve()}")
    print(f"Master rows: {len(master):,}")
    print(f"Target candidates: {TARGET_CANDIDATES:,}")
    print("Fixed by Material_ID + ParamSet_ID:")
    print("  Eg / Chi / Eps_r / mu_n / mu_p")
    print("Only adjustable:")
    print("  Abs: Thickness / log10_NA / log10_Nt")
    print("  ETL: Thickness / log10_ND / log10_Nt")
    print("  HTL: Thickness / log10_NA / log10_Nt")
    print("Model input remains: Raw24 + 3 Abs_Family one-hot = 27")
    print("Material_ID / ParamSet_ID are NOT model inputs.")

    # --------------------------------------------------------
    # Fixed-property audit
    # --------------------------------------------------------
    conflicts = audit_fixed_properties(master)
    conflicts.to_csv(
        OUTPUT_DIR / "Fixed_Property_Conflicts.csv",
        index=False,
    )

    if conflicts.empty:
        print("\nFixed-property audit: PASS, no conflicts.")
    else:
        print("\nFixed-property audit found conflicts:")
        print(conflicts.to_string(index=False))
        if EXCLUDE_CONFLICTING_PARAMSETS:
            print(
                "\nConflicting Material+ParamSet profiles will be EXCLUDED."
            )
        else:
            raise RuntimeError(
                "Fixed-property conflicts exist. Correct Master first."
            )

    # --------------------------------------------------------
    # Build valid profiles
    # --------------------------------------------------------
    abs_profiles = build_profile_table(
        master,
        "Abs",
        ABS_ID,
        ABS_PID,
        ABS_FIXED,
        ABS_TUNE,
        conflicts,
        family_col=FAMILY_COL,
    )

    etl_profiles = build_profile_table(
        master,
        "ETL",
        ETL_ID,
        ETL_PID,
        ETL_FIXED,
        ETL_TUNE,
        conflicts,
    )

    htl_profiles = build_profile_table(
        master,
        "HTL",
        HTL_ID,
        HTL_PID,
        HTL_FIXED,
        HTL_TUNE,
        conflicts,
    )

    public_profile_table(abs_profiles).to_csv(
        OUTPUT_DIR / "Valid_Abs_Material_ParamSets.csv",
        index=False,
    )
    public_profile_table(etl_profiles).to_csv(
        OUTPUT_DIR / "Valid_ETL_Material_ParamSets.csv",
        index=False,
    )
    public_profile_table(htl_profiles).to_csv(
        OUTPUT_DIR / "Valid_HTL_Material_ParamSets.csv",
        index=False,
    )

    a_meta, _ = build_role_meta(
        abs_profiles,
        ABS_ID,
        ABS_PID,
        ABS_FIXED,
        ABS_TUNE,
        family_col=FAMILY_COL,
    )
    e_meta, _ = build_role_meta(
        etl_profiles,
        ETL_ID,
        ETL_PID,
        ETL_FIXED,
        ETL_TUNE,
    )
    h_meta, _ = build_role_meta(
        htl_profiles,
        HTL_ID,
        HTL_PID,
        HTL_FIXED,
        HTL_TUNE,
    )

    na = len(a_meta)
    ne = len(e_meta)
    nh = len(h_meta)

    material_triple_space = (
        abs_profiles[ABS_ID].nunique()
        * etl_profiles[ETL_ID].nunique()
        * htl_profiles[HTL_ID].nunique()
    )

    profile_triple_space = na * ne * nh

    print("\nValid Material+ParamSet profiles:")
    print(
        f"  Abs profiles = {na:,} | "
        f"materials={abs_profiles[ABS_ID].nunique():,}"
    )
    print(
        f"  ETL profiles = {ne:,} | "
        f"materials={etl_profiles[ETL_ID].nunique():,}"
    )
    print(
        f"  HTL profiles = {nh:,} | "
        f"materials={htl_profiles[HTL_ID].nunique():,}"
    )
    print(f"\nMaterial triple space = {material_triple_space:,}")
    print(
        "Material+ParamSet profile triple space = "
        f"{profile_triple_space:,}"
    )

    # --------------------------------------------------------
    # Balanced quota = 19 or 20 per profile triple
    # --------------------------------------------------------
    rng_alloc = np.random.default_rng(RANDOM_STATE)
    quota, base_quota, extra_count, _ = make_balanced_quota(
        profile_triple_space,
        TARGET_CANDIDATES,
        rng_alloc,
    )

    n_base = int((quota == base_quota).sum())
    n_extra = int((quota == (base_quota + 1)).sum())

    print("\nBalanced profile-triple allocation:")
    print(
        f"  base quota per triple = {base_quota}"
    )
    print(
        f"  triples with {base_quota} candidates = {n_base:,}"
    )
    print(
        f"  triples with {base_quota + 1} candidates = {n_extra:,}"
    )
    print(
        f"  exact quota sum = {int(quota.sum()):,}"
    )

    # Theoretical local capacity audit.
    capacities = np.empty(profile_triple_space, dtype=np.int64)
    idx = 0
    for a in a_meta:
        for e in e_meta:
            ae = int(a["capacity"] * e["capacity"])
            for h in h_meta:
                capacities[idx] = int(ae * h["capacity"])
                idx += 1

    print("\nTheoretical tunable Cartesian space per profile triple:")
    print(
        f"  min={int(capacities.min()):,} | "
        f"median={int(np.median(capacities)):,} | "
        f"max={int(capacities.max()):,}"
    )

    if np.any(capacities < quota.astype(np.int64)):
        bad = int(np.sum(capacities < quota.astype(np.int64)))
        raise RuntimeError(
            f"{bad} profile triples have theoretical capacity below quota."
        )

    # --------------------------------------------------------
    # Existing-space sets / hashes
    # --------------------------------------------------------
    existing_material_triples = set(
        zip(
            master[ABS_ID].astype(str),
            master[ETL_ID].astype(str),
            master[HTL_ID].astype(str),
        )
    )

    existing_paramset_triples = set(
        zip(
            master[ABS_ID].astype(str),
            master[ABS_PID].map(pid_key),
            master[ETL_ID].astype(str),
            master[ETL_PID].map(pid_key),
            master[HTL_ID].astype(str),
            master[HTL_PID].map(pid_key),
        )
    )

    master_same_triple_counts = Counter(
        zip(
            master[ABS_ID].astype(str),
            master[ABS_PID].map(pid_key),
            master[ETL_ID].astype(str),
            master[ETL_PID].map(pid_key),
            master[HTL_ID].astype(str),
            master[HTL_PID].map(pid_key),
        )
    )

    print("\nBuilding exact Master Raw24 dedup set...")
    master_hashes = master_raw24_digest_set(master)
    if len(master_hashes) != len(master):
        raise RuntimeError(
            "Master contains duplicate Raw24 rows; expected unique Raw24."
        )
    print(
        f"  exact Master Raw24 hashes = {len(master_hashes):,}"
    )

    accepted_hashes = set()

    # --------------------------------------------------------
    # Load Run24 final winner models once
    # --------------------------------------------------------
    manifest = load_manifest()
    model_bundle = load_model_bundle(manifest)

    # --------------------------------------------------------
    # Balanced generation + chunk prediction + split export
    # --------------------------------------------------------
    rng_gen = np.random.default_rng(RANDOM_STATE + 1)
    triple_order = rng_gen.permutation(profile_triple_space)

    buffer = new_buffer()
    audit_rows = []

    generated_total = 0
    processed_total = 0
    valid_prediction_total = 0
    part_no = 0

    candidate_type_counts = Counter()

    top_pce_pool = None
    top_conservative_pool = None
    diverse_pool = None

    expected_parts = int(
        math.ceil(TARGET_CANDIDATES / FULL_OUTPUT_PART_ROWS)
    )

    def process_current_buffer(buf):
        nonlocal processed_total
        nonlocal valid_prediction_total
        nonlocal part_no
        nonlocal top_pce_pool
        nonlocal top_conservative_pool
        nonlocal diverse_pool

        n = buffer_size(buf)
        if n == 0:
            return new_buffer()

        part_no += 1
        start_id = processed_total + 1
        chunk = buffer_to_dataframe(buf, start_id)

        print("\n" + "-" * 120)
        print(
            f"[PART {part_no:02d}/{expected_parts:02d}] "
            f"predicting {len(chunk):,} candidates | "
            f"global rows {start_id:,}-{processed_total + len(chunk):,}"
        )
        print("-" * 120)

        pred = predict_chunk(chunk, model_bundle)

        valid = pred[pred["Physical_Prediction_Sanity"]].copy()
        valid_prediction_total += int(len(valid))

        top_pce_pool = update_top_pool(
            top_pce_pool,
            valid,
            TOP_N,
            conservative=False,
        )

        top_conservative_pool = update_top_pool(
            top_conservative_pool,
            valid,
            TOP_N,
            conservative=True,
        )

        diverse_pool = update_diverse_pool(
            diverse_pool,
            valid,
        )

        out_path = (
            FULL_PART_DIR
            / f"All_Candidate_Predictions_Part{part_no:02d}.csv"
        )

        pred.to_csv(out_path, index=False)
        processed_total += int(len(pred))

        print(
            f"[saved] {out_path} | "
            f"processed={processed_total:,}/{TARGET_CANDIDATES:,}"
        )

        # Release this part before generating/predicting the next one.
        del pred, chunk, valid

        return new_buffer()

    print("\nGenerating balanced globally unique NEW Raw24 candidates...")

    for order_pos, triple_idx_raw in enumerate(triple_order, start=1):
        triple_idx = int(triple_idx_raw)

        ai = triple_idx // (ne * nh)
        rem = triple_idx % (ne * nh)
        ei = rem // nh
        hi = rem % nh

        a = a_meta[ai]
        e = e_meta[ei]
        h = h_meta[hi]

        q = int(quota[triple_idx])

        raw_mat, audit = sample_profile_triple(
            rng_gen,
            a,
            e,
            h,
            q,
            master_hashes,
            accepted_hashes,
        )

        material_key = (
            a["material"],
            e["material"],
            h["material"],
        )

        paramset_key = (
            a["material"],
            pid_key(a["paramset"]),
            e["material"],
            pid_key(e["paramset"]),
            h["material"],
            pid_key(h["paramset"]),
        )

        material_seen = material_key in existing_material_triples
        paramset_seen = paramset_key in existing_paramset_triples

        append_block_to_buffer(
            buffer,
            raw_mat,
            a,
            e,
            h,
            material_seen,
            paramset_seen,
        )

        if not material_seen:
            candidate_type = (
                "NEW_material_combination_from_existing_materials"
            )
        elif not paramset_seen:
            candidate_type = (
                "Existing_material_combo__NEW_ParamSet_combination"
            )
        else:
            candidate_type = (
                "Existing_material_and_ParamSet_combo__"
                "NEW_allowed_parameter_configuration"
            )

        candidate_type_counts[candidate_type] += q

        generated_total += q

        audit_rows.append({
            "Profile_Triple_Index_0Based": triple_idx,
            ABS_ID: a["material"],
            ABS_PID: a["paramset"],
            ETL_ID: e["material"],
            ETL_PID: e["paramset"],
            HTL_ID: h["material"],
            HTL_PID: h["paramset"],
            "Quota": q,
            "Generated": int(len(raw_mat)),
            "Theoretical_Config_Space": int(
                audit["Theoretical_Config_Space"]
            ),
            "Master_Rows_Same_Profile_Triple": int(
                master_same_triple_counts.get(paramset_key, 0)
            ),
            "Random_Draws": int(audit["Random_Draws"]),
            "Unique_Local_Codes_Tried": int(
                audit["Unique_Local_Codes_Tried"]
            ),
            "Rejected_Exact_Master_Raw24": int(
                audit["Rejected_Exact_Master_Raw24"]
            ),
            "Rejected_Global_Raw24_Duplicate": int(
                audit["Rejected_Global_Raw24_Duplicate"]
            ),
            "Material_Triple_Seen_In_Master": bool(material_seen),
            "Material_ParamSet_Triple_Seen_In_Master": bool(paramset_seen),
            "Candidate_Type": candidate_type,
        })

        if (
            order_pos % 5000 == 0
            or order_pos == profile_triple_space
        ):
            print(
                f"[generate] profile triples="
                f"{order_pos:,}/{profile_triple_space:,} | "
                f"generated={generated_total:,}/{TARGET_CANDIDATES:,} | "
                f"buffer={buffer_size(buffer):,}"
            )

        if buffer_size(buffer) >= FULL_OUTPUT_PART_ROWS:
            buffer = process_current_buffer(buffer)

    # Flush final partial part.
    buffer = process_current_buffer(buffer)

    if generated_total != TARGET_CANDIDATES:
        raise RuntimeError(
            f"Generated {generated_total:,}, expected {TARGET_CANDIDATES:,}."
        )

    if len(accepted_hashes) != TARGET_CANDIDATES:
        raise RuntimeError(
            "Global Raw24 uniqueness check failed: accepted hash count "
            f"{len(accepted_hashes):,} != target {TARGET_CANDIDATES:,}."
        )

    if processed_total != TARGET_CANDIDATES:
        raise RuntimeError(
            f"Processed {processed_total:,}, expected {TARGET_CANDIDATES:,}."
        )

    # --------------------------------------------------------
    # Save coverage audit / generation summary
    # --------------------------------------------------------
    coverage = pd.DataFrame(audit_rows)
    coverage.to_csv(
        OUTPUT_DIR / "Profile_Triple_Coverage_Audit.csv",
        index=False,
    )

    coverage_summary = pd.DataFrame([
        {
            "Target_Candidates": int(TARGET_CANDIDATES),
            "Profile_Triple_Space": int(profile_triple_space),
            "Profiles_With_19": int((coverage["Generated"] == 19).sum()),
            "Profiles_With_20": int((coverage["Generated"] == 20).sum()),
            "Min_Generated_Per_Profile_Triple": int(
                coverage["Generated"].min()
            ),
            "Max_Generated_Per_Profile_Triple": int(
                coverage["Generated"].max()
            ),
            "Mean_Generated_Per_Profile_Triple": float(
                coverage["Generated"].mean()
            ),
            "Total_Rejected_Exact_Master_Raw24": int(
                coverage["Rejected_Exact_Master_Raw24"].sum()
            ),
            "Total_Rejected_Global_Raw24_Duplicate": int(
                coverage["Rejected_Global_Raw24_Duplicate"].sum()
            ),
            "Unique_Accepted_Raw24": int(len(accepted_hashes)),
            "Physically_Sane_Predictions": int(valid_prediction_total),
            "Full_Output_Parts": int(part_no),
        }
    ])

    coverage_summary.to_csv(
        OUTPUT_DIR / "Candidate_Generation_Summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Final exact global Top lists
    # --------------------------------------------------------
    if top_pce_pool is None or top_pce_pool.empty:
        raise RuntimeError("No physically sane candidates available for ranking.")

    top_pce = sort_by_pce(top_pce_pool).head(TOP_N).reset_index(drop=True)
    top_pce.insert(
        0,
        "Rank_By_PCE",
        np.arange(1, len(top_pce) + 1),
    )

    top_conservative = (
        sort_conservative(top_conservative_pool)
        .head(TOP_N)
        .reset_index(drop=True)
    )
    top_conservative.insert(
        0,
        "Rank_Conservative",
        np.arange(1, len(top_conservative) + 1),
    )

    diverse = (
        sort_by_pce(diverse_pool)
        .head(SCAPS_TOP_N)
        .reset_index(drop=True)
    )
    diverse.insert(
        0,
        "Diverse_SCAPS_Rank",
        np.arange(1, len(diverse) + 1),
    )

    top_pce.to_csv(
        OUTPUT_DIR / f"Top{TOP_N}_By_PCE.csv",
        index=False,
    )

    top_conservative.to_csv(
        OUTPUT_DIR / f"Top{TOP_N}_Conservative.csv",
        index=False,
    )

    top_pce.head(SCAPS_TOP_N).to_csv(
        OUTPUT_DIR / f"Top{SCAPS_TOP_N}_By_PCE_For_SCAPS.csv",
        index=False,
    )

    diverse.to_csv(
        OUTPUT_DIR / f"Top{SCAPS_TOP_N}_Diverse_For_SCAPS.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Console preview
    # --------------------------------------------------------
    preview_cols = [
        "Rank_By_PCE",
        "Candidate_ID",
        ABS_ID,
        ABS_PID,
        ETL_ID,
        ETL_PID,
        HTL_ID,
        HTL_PID,
        "Abs_Thickness_nm",
        "Abs_log10_NA",
        "Abs_log10_Nt",
        "ETL_Thickness_nm",
        "ETL_log10_ND",
        "ETL_log10_Nt",
        "HTL_Thickness_nm",
        "HTL_log10_NA",
        "HTL_log10_Nt",
        "Voc_Pred_Mean",
        "Jsc_Pred_Mean",
        "FF_Pred_Mean",
        "PCE_Pred_Mean",
        "PCE_Pred_Std",
        "PCE_LCB1",
        "Abs_Delta_PCE_Direct_vs_Implied",
    ]

    print("\n" + "=" * 120)
    print("RUN26 TOP 20 BY PREDICTED PCE")
    print("=" * 120)
    print(
        top_pce[preview_cols]
        .head(SCAPS_TOP_N)
        .to_string(index=False)
    )

    print("\nCandidate type counts:")
    for k, v in candidate_type_counts.most_common():
        print(f"  {k}: {v:,}")

    print("\nCoverage check:")
    print(
        f"  profile triples covered = {len(coverage):,}/"
        f"{profile_triple_space:,}"
    )
    print(
        f"  generated per profile triple = "
        f"{int(coverage['Generated'].min())}-"
        f"{int(coverage['Generated'].max())}"
    )
    print(
        f"  unique NEW Raw24 = {len(accepted_hashes):,}"
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------
    save_json(
        OUTPUT_DIR / "Run26_Metadata.json",
        {
            "generated_at": now_text(),
            "master": str(MASTER_PATH),
            "model_source_dir": str(FINAL_DIR),
            "model_manifest": str(MANIFEST_PATH),
            "random_state": int(RANDOM_STATE),
            "target_candidates": int(TARGET_CANDIDATES),
            "actual_candidates": int(generated_total),
            "full_output_part_rows_target": int(FULL_OUTPUT_PART_ROWS),
            "full_output_parts_actual": int(part_no),
            "prediction_batch_size": int(PREDICTION_BATCH_SIZE),
            "fixed_properties": {
                "Abs": ABS_FIXED,
                "ETL": ETL_FIXED,
                "HTL": HTL_FIXED,
            },
            "adjustable_properties": {
                "Abs": ABS_TUNE,
                "ETL": ETL_TUNE,
                "HTL": HTL_TUNE,
            },
            "conflicting_paramsets_excluded": bool(
                EXCLUDE_CONFLICTING_PARAMSETS
            ),
            "fixed_property_conflict_count": int(len(conflicts)),
            "valid_abs_profiles": int(na),
            "valid_etl_profiles": int(ne),
            "valid_htl_profiles": int(nh),
            "material_triple_space": int(material_triple_space),
            "paramset_profile_triple_space": int(profile_triple_space),
            "balanced_base_quota": int(base_quota),
            "balanced_extra_triples": int(extra_count),
            "triples_at_base_quota": int(n_base),
            "triples_at_base_plus_one_quota": int(n_extra),
            "min_theoretical_config_space_per_profile_triple": int(
                capacities.min()
            ),
            "median_theoretical_config_space_per_profile_triple": float(
                np.median(capacities)
            ),
            "max_theoretical_config_space_per_profile_triple": int(
                capacities.max()
            ),
            "global_raw24_unique_count": int(len(accepted_hashes)),
            "candidate_type_counts": dict(candidate_type_counts),
            "physically_sane_prediction_count": int(
                valid_prediction_total
            ),
            "model_input": "Raw24 + Abs_Family one-hot = 27",
            "material_and_paramset_ids_as_model_inputs": False,
            "derived_model_input_count": 0,
            "primary_ranking": "PCE_Pred_Mean descending",
            "conservative_ranking": "PCE_Pred_Mean - PCE_Pred_Std",
            "formal_screening_rule": (
                "All valid Abs Material+ParamSet x ETL Material+ParamSet x "
                "HTL Material+ParamSet triples are covered. Each triple is "
                "allocated 19 or 20 globally unique NEW Raw24 candidates. "
                "Material+ParamSet fixes Eg/Chi/Eps/mu_n/mu_p; only observed "
                "Thickness and NA/ND/Nt values are sampled. Run24 strict "
                "winner models score all candidates; no model is retrained."
            ),
        },
    )

    print("\n" + "=" * 120)
    print("Run26 finished successfully.")
    print("=" * 120)
    print(f"Outputs: {OUTPUT_DIR.resolve()}")
    print(f"Finished: {now_text()}")


if __name__ == "__main__":
    main()
