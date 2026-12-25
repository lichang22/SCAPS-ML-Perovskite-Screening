import os
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run54: Matched-setting random control sampling.

Source:
    Run26 immutable candidate pool
    Run35 matched-support records
    Run51 historical simulation results

No ML performance-based selection.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

# ============================================================
# 1. Configuration
# ============================================================

HOME = Path(os.environ.get("SCAPS_PROJECT_HOME", str(Path.home())))

ROOT = HOME / "paper_revision4/Run54"

SOURCE = (
    HOME / "yunxing88"
    / "Run26_Balanced_2M_ParamSet_Structure_Screening_outputs"
    / "All_Candidate_Predictions_Parts"
)

RUN35 = (
    HOME / "paper_revision"
    / "Run33_Paired_Training"
    / "Run35_outputs"
)

OUT = ROOT / "results"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_RANDOM = 20
MAX_PER_ABSORBER = 2

NA_LOG = 19.0
NT_LOG = 14.0

THICKNESS_MIN = 900.0
THICKNESS_MAX = 1200.0

rng = np.random.default_rng(SEED)

ID = "Candidate_ID"

LAYERS = ["Abs", "ETL", "HTL"]

RAW24 = []

for layer in LAYERS:

    doping = (
        "log10_ND"
        if layer == "ETL"
        else "log10_NA"
    )

    RAW24.extend([
        f"{layer}_Thickness_nm",
        f"{layer}_Eg_eV",
        f"{layer}_Chi_eV",
        f"{layer}_Eps_r",
        f"{layer}_mu_n",
        f"{layer}_mu_p",
        f"{layer}_{doping}",
        f"{layer}_log10_Nt"
    ])

IDS = [
    ID,
    "Abs_Family",
    "Abs_Material_ID",
    "Abs_ParamSet_ID",
    "ETL_Material_ID",
    "ETL_ParamSet_ID",
    "HTL_Material_ID",
    "HTL_ParamSet_ID",
    "Material_Triple_Seen_In_Master",
    "Material_ParamSet_Triple_Seen_In_Master",
    "Candidate_Type"
]

SOURCE_COLS = IDS + RAW24

SUPPORT_COLS = [
    ID,
    "Abs_Profile_Seen",
    "ETL_Profile_Seen",
    "HTL_Profile_Seen",
    "All_Profiles_Seen",
    "Raw24_In_Training_Range",
    "Matched_Support"
]

STRUCTURE_COLS = [
    "Abs_Material_ID",
    "Abs_ParamSet_ID",
    "ETL_Material_ID",
    "ETL_ParamSet_ID",
    "HTL_Material_ID",
    "HTL_ParamSet_ID"
] + RAW24


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def bool_series(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    require(
        values.isin(
            ["true", "false", "1", "0"]
        ).all(),
        "Unexpected Boolean value"
    )

    return values.isin(["true", "1"])


def matched_setting(d):

    return (
        np.isclose(
            d["Abs_log10_NA"],
            NA_LOG,
            rtol=0,
            atol=1e-9
        )
        &
        np.isclose(
            d["Abs_log10_Nt"],
            NT_LOG,
            rtol=0,
            atol=1e-9
        )
        &
        d["Abs_Thickness_nm"].between(
            THICKNESS_MIN,
            THICKNESS_MAX,
            inclusive="both"
        )
    )


# ============================================================
# 2. Historical cohort
# ============================================================

ml_file = OUT / "Run54_Historical_ML25.csv"

ml25 = pd.read_csv(ml_file)

require(len(ml25) == 25, "ML cohort must contain 25")

require(
    ml25[ID].is_unique,
    "Duplicated historical ML IDs"
)

ml_ids = set(ml25[ID])

excluded = pd.read_csv(
    OUT / "Run54_Historical_Excluded_IDs.csv"
)

excluded_ids = set(excluded[ID])

require(
    ml_ids.issubset(excluded_ids),
    "Historical exclusion list incomplete"
)

print("=" * 80)
print("Run54: Matched-setting random control")
print("=" * 80)

print("Historical ML devices:", len(ml_ids))
print("Excluded historical IDs:", len(excluded_ids))
print("Random seed:", SEED)

# ============================================================
# 3. Scan all eight candidate partitions
# ============================================================

eligible_parts = []
historical_parts = []
audit = []

total_rows = 0

for part in range(1, 9):

    source_file = (
        SOURCE
        / f"All_Candidate_Predictions_Part{part:02d}.csv"
    )

    support_file = (
        RUN35
        / f"part{part:02d}"
        / "predictions.csv.gz"
    )

    require(
        source_file.exists(),
        f"Missing source: {source_file}"
    )

    require(
        support_file.exists(),
        f"Missing support: {support_file}"
    )

    print(
        f"\nReading part {part:02d}/08",
        flush=True
    )

    d = pd.read_csv(
        source_file,
        usecols=SOURCE_COLS
    )

    s = pd.read_csv(
        support_file,
        usecols=SUPPORT_COLS
    )

    require(
        len(d) == len(s),
        f"Part {part}: row count mismatch"
    )

    expected_part_rows = {
        1: 250004,
        2: 250003,
        3: 250017,
        4: 250006,
        5: 250008,
        6: 250008,
        7: 250000,
        8: 249954
    }

    require(
        len(d) == expected_part_rows[part],
        f"Part {part}: expected "
        f"{expected_part_rows[part]} rows, "
        f"found {len(d)}"
    )

    require(
        d[ID].is_unique and s[ID].is_unique,
        f"Part {part}: duplicated IDs"
    )

    expected = np.array([
        f"R26_CAND_{i:07d}"
        for i in range(
            total_rows + 1,
            total_rows + len(d) + 1
        )
    ])

    require(
        np.array_equal(d[ID].to_numpy(), expected),
        f"Part {part}: unexpected candidate sequence"
    )

    require(
        np.array_equal(
            d[ID].to_numpy(),
            s[ID].to_numpy()
        ),
        f"Part {part}: candidate alignment mismatch"
    )

    for col in SUPPORT_COLS[1:]:

        d[col] = bool_series(s[col]).to_numpy()

    require(
        (
            d["Matched_Support"]
            ==
            (
                d["All_Profiles_Seen"]
                & d["Raw24_In_Training_Range"]
            )
        ).all(),
        "Matched-support consistency failure"
    )

    setting = matched_setting(d)

    supported = d["Matched_Support"]

    historical = d[ID].isin(excluded_ids)

    complete = (
        d[SOURCE_COLS].notna().all(axis=1)
        &
        np.isfinite(
            d[RAW24].to_numpy(dtype=float)
        ).all(axis=1)
    )

    eligible = (
        setting
        & supported
        & ~historical
        & complete
    )

    historical_parts.append(
        d.loc[historical].copy()
    )

    eligible_parts.append(
        d.loc[eligible].copy()
    )

    record = {
        "Part": part,
        "Total": int(len(d)),
        "Matched_Setting": int(setting.sum()),
        "Matched_Setting_and_Support": int(
            (setting & supported).sum()
        ),
        "Historical_Excluded": int(
            (setting & supported & historical).sum()
        ),
        "Eligible": int(eligible.sum())
    }

    audit.append(record)

    total_rows += len(d)

    print(record, flush=True)

    del d, s

require(
    total_rows == 2000000,
    f"Unexpected total: {total_rows}"
)

# ============================================================
# 4. Audit historical ML device settings
# ============================================================

historical = pd.concat(
    historical_parts,
    ignore_index=True
)

require(
    historical[ID].is_unique,
    "Historical IDs repeated across partitions"
)

ml_settings = historical[
    historical[ID].isin(ml_ids)
].copy()

require(
    len(ml_settings) == 25,
    "Not all ML devices found in Run26"
)

ml_settings["Matched_Setting"] = (
    matched_setting(ml_settings)
)

ml_settings.to_csv(
    OUT / "Run54_ML25_Setting_Audit.csv",
    index=False
)

print("\nHistorical ML setting audit:")

print(
    ml_settings[
        [
            ID,
            "Abs_Material_ID",
            "Abs_Thickness_nm",
            "Abs_log10_NA",
            "Abs_log10_Nt",
            "Matched_Setting",
            "Matched_Support"
        ]
    ].to_string(index=False)
)

require(
    ml_settings["Matched_Setting"].all(),
    "Historical ML25 does not fully match settings. "
    "Review Run54_ML25_Setting_Audit.csv."
)

require(
    ml_settings["Matched_Support"].all(),
    "Historical ML25 contains unsupported devices"
)

# ============================================================
# 5. Build eligible population
# ============================================================

pool = pd.concat(
    eligible_parts,
    ignore_index=True
)

require(
    pool[ID].is_unique,
    "Duplicate candidate IDs in eligible pool"
)

# Remove physical duplicates of historical devices.

historical_keys = (
    historical[STRUCTURE_COLS]
    .drop_duplicates()
    .assign(_historical=True)
)

pool = pool.merge(
    historical_keys,
    on=STRUCTURE_COLS,
    how="left",
    validate="many_to_one"
)

before_historical = len(pool)

pool = (
    pool.loc[pool["_historical"].isna()]
    .drop(columns="_historical")
)

historical_structure_removed = (
    before_historical - len(pool)
)

# Remove physically identical candidate configurations.

before_dedup = len(pool)

pool = (
    pool.sort_values(ID)
    .drop_duplicates(subset=STRUCTURE_COLS)
    .reset_index(drop=True)
)

duplicate_removed = before_dedup - len(pool)

capacity = (
    pool.groupby("Abs_Material_ID")
    .size()
    .clip(upper=MAX_PER_ABSORBER)
    .sum()
)

require(
    capacity >= N_RANDOM,
    "Insufficient eligible sampling capacity"
)

print("\nEligible population:", len(pool))
print(
    "Eligible absorber materials:",
    pool["Abs_Material_ID"].nunique()
)

print(
    "Historical structure duplicates removed:",
    historical_structure_removed
)

print(
    "Internal structure duplicates removed:",
    duplicate_removed
)

pool.to_csv(
    OUT / "Run54_Eligible_Pool.csv.gz",
    index=False,
    compression="gzip"
)

# ============================================================
# 6. Random sampling without replacement
# ============================================================

pool["Random_Key"] = rng.random(len(pool))

shuffled = pool.sort_values(
    ["Random_Key", ID]
)

counts = {}
selected_indices = []

for idx, row in shuffled.iterrows():

    material = row["Abs_Material_ID"]

    if counts.get(material, 0) >= MAX_PER_ABSORBER:
        continue

    selected_indices.append(idx)

    counts[material] = counts.get(material, 0) + 1

    if len(selected_indices) == N_RANDOM:
        break

selected = pool.loc[selected_indices].copy()

selected.insert(
    0,
    "Selection_Rank",
    range(1, len(selected) + 1)
)

selected.insert(
    1,
    "Run54_ID",
    [
        f"R54_{i:03d}"
        for i in range(1, len(selected) + 1)
    ]
)

selected["Selection_Group"] = (
    "Matched_Random20"
)

# ============================================================
# 7. Final sampling audit
# ============================================================

require(
    len(selected) == N_RANDOM,
    "Random sample size mismatch"
)

require(
    selected[ID].is_unique,
    "Duplicate selected candidates"
)

require(
    not selected.duplicated(
        subset=STRUCTURE_COLS
    ).any(),
    "Duplicate physical configurations"
)

require(
    matched_setting(selected).all(),
    "Matched-setting violation"
)

require(
    selected["Matched_Support"].all(),
    "Unsupported selected candidate"
)

require(
    not selected[ID].isin(excluded_ids).any(),
    "Historical candidate overlap"
)

require(
    selected["Abs_Material_ID"]
    .value_counts().max()
    <= MAX_PER_ABSORBER,
    "Absorber diversity constraint violated"
)

# ============================================================
# 8. Save outputs
# ============================================================

selected_file = (
    OUT / "Run54_Matched_Random20.csv"
)

selected.to_csv(
    selected_file,
    index=False
)

pd.DataFrame(audit).to_csv(
    OUT / "Run54_Partition_Audit.csv",
    index=False
)

distribution = pd.concat(
    [
        pool["Abs_Material_ID"]
        .value_counts()
        .rename("Eligible_N"),

        selected["Abs_Material_ID"]
        .value_counts()
        .rename("Selected_N"),

        ml25["Abs_Material_ID"]
        .value_counts()
        .rename("Historical_ML_N")
    ],
    axis=1
).fillna(0).astype(int)

distribution.to_csv(
    OUT / "Run54_Absorber_Distribution.csv"
)

metadata = {
    "status": "sampling_complete",
    "random_seed": SEED,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "candidate_rows": total_rows,
    "historical_ml_n": len(ml25),
    "excluded_id_n": len(excluded_ids),
    "eligible_n": len(pool),
    "eligible_absorbers": int(
        pool["Abs_Material_ID"].nunique()
    ),
    "selected_n": len(selected),
    "selected_absorbers": int(
        selected["Abs_Material_ID"].nunique()
    ),
    "max_per_absorber": MAX_PER_ABSORBER,
    "Abs_log10_NA": NA_LOG,
    "Abs_log10_Nt": NT_LOG,
    "thickness_nm": [
        THICKNESS_MIN,
        THICKNESS_MAX
    ],
    "matched_support_required": True,
    "prediction_based_filter": False,
    "prediction_based_ranking": False,
    "historical_structure_duplicates_removed":
        historical_structure_removed,
    "internal_duplicates_removed":
        duplicate_removed,
    "sampling_method":
        "Random permutation with absorber cap",
    "historical_ml_sha256": sha256(ml_file),
    "selected_csv_sha256": sha256(selected_file),
    "selected_ids": selected[ID].tolist()
}

with open(
    OUT / "Run54_Metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("SELECTED RANDOM DEVICES")
print("=" * 80)

print(
    selected[
        [
            "Run54_ID",
            ID,
            "Abs_Family",
            "Abs_Material_ID",
            "ETL_Material_ID",
            "HTL_Material_ID",
            "Abs_Thickness_nm",
            "Abs_log10_NA",
            "Abs_log10_Nt"
        ]
    ].to_string(index=False)
)

print("\nAbsorber distribution:")

print(
    selected["Abs_Material_ID"]
    .value_counts()
)

print("\nMetadata:")

print(json.dumps(metadata, indent=2))

print("\nRUN54 SAMPLING PASSED")

