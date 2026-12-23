#!/usr/bin/env python3
"""
Run48: Candidate architecture overlap and numerical-status audit.

Retrospectively reconstructed for release v1.2.0.
The original audit outputs are preserved unchanged.
"""

from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
ORIGINAL = BASE / "results" / "Run48_Audit_Results"
OUTPUT = BASE / "results" / "Run48_Reproduced"

OUTPUT.mkdir(parents=True, exist_ok=True)

ARCH = [
    "ETL_Material_ID",
    "Abs_Material_ID",
    "HTL_Material_ID",
]

def load(name):
    return pd.read_csv(DATA / name)

def save(df, name):
    df.to_csv(OUTPUT / name, index=False)
    print(f"Saved: {name}, shape={df.shape}")

def require(condition, message):
    if not condition:
        raise ValueError(message)

print("=" * 70)
print("Run48 reconstructed architecture audit")
print("=" * 70)

# 1. Load independent source tables

manifest = load("Run36_Simulation_manifest.csv")
qc = load("R36_3_Numerical_QC_Merged52.csv")
membership = load("Run36_Selection_membership.csv")
anomaly = load("Run43_Anomaly_Manifest37.csv")
exclusion = load("Run44_Exclusion37.csv")

original1442 = load("Original_Matched_1442.csv")
p1_1442 = load("P1_Matched_1442.csv")
p1_1405 = load("P1_Matched_1405.csv")

# 2. Check the exclusion manifest

excluded_ids = set(exclusion["Master_Row_ID"])
anomaly_ids = set(anomaly["Master_Row_ID"])

require(len(excluded_ids) == 37,
        "Unexpected exclusion count")

require(excluded_ids == anomaly_ids,
        "Anomaly and exclusion IDs differ")

for frame in [original1442, p1_1442, p1_1405]:
    require(frame["Master_Row_ID"].is_unique,
            "Duplicate Master_Row_ID")

ids_original = set(original1442["Master_Row_ID"])
ids_p1 = set(p1_1442["Master_Row_ID"])
ids_reduced = set(p1_1405["Master_Row_ID"])

require(ids_original == ids_p1,
        "Original and P1 matched IDs differ")

require(ids_p1 - excluded_ids == ids_reduced,
        "Reduced dataset IDs are inconsistent")

require(len(original1442) == 1442,
        "Unexpected original dataset size")

require(len(p1_1442) == 1442,
        "Unexpected P1 dataset size")

require(len(p1_1405) == 1405,
        "Unexpected reduced dataset size")

print("\nExclusion audit:")
print("Original matched:", len(original1442))
print("P1 matched:", len(p1_1442))
print("Excluded:", len(excluded_ids))
print("Reduced P1:", len(p1_1405))
print("Exclusion ID consistency: PASS")

# 3. Reconstruct the 52-device audit

columns = [
    "Run_ID",
    "Candidate_ID",
    "Primary",
    "Group_membership",
    "Abs_Eg_eV",
] + ARCH

device = manifest[columns].copy()

device.insert(
    0,
    "ID",
    device["Run_ID"].str.replace(
        r"_P1$", "", regex=True
    )
)

require(device["ID"].is_unique,
        "Duplicate simulation IDs")

require(qc["ID"].is_unique,
        "Duplicate numerical QC IDs")

require(set(device["ID"]) == set(qc["ID"]),
        "Manifest and numerical QC IDs differ")

device = device.merge(
    qc,
    on="ID",
    how="left",
    validate="one_to_one"
)

device = device.sort_values(
    "ID"
).reset_index(drop=True)

require(len(device) == 52,
        "Unexpected device count")

primary_mask = (
    device["Primary"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("true")
)

primary = device.loc[
    primary_mask
].reset_index(drop=True)

require(len(primary) == 51,
        "Unexpected primary device count")

require(primary["Candidate_ID"].is_unique,
        "Duplicate primary candidate IDs")

save(device, "Run48_Device_Audit52.csv")
save(primary, "Run48_Primary51.csv")

# 4. Architecture overlap

require(not anomaly[ARCH].isna().any().any(),
        "Missing anomaly material IDs")

require(not device[ARCH].isna().any().any(),
        "Missing candidate material IDs")

anomaly_counts = (
    anomaly.groupby(ARCH)
    .size()
    .reset_index(name="Anomaly_records")
)

primary_counts = (
    primary.groupby(ARCH)
    .size()
    .reset_index(name="Primary_matches")
)

all_counts = (
    device.groupby(ARCH)
    .size()
    .reset_index(name="All_matches")
)

overlap = (
    anomaly_counts
    .merge(primary_counts, on=ARCH, how="left")
    .merge(all_counts, on=ARCH, how="left")
)

for col in ["Primary_matches", "All_matches"]:
    overlap[col] = (
        overlap[col].fillna(0).astype(int)
    )

overlap = overlap.sort_values(
    ARCH
).reset_index(drop=True)

save(overlap, "Run48_Anomaly_Overlap.csv")

print("\nArchitecture overlap:")
print(overlap.to_string(index=False))

# 5. CIGSe material identity check

cigse = device.loc[
    device["ETL_Material_ID"].eq("SnS2")
    & device["Abs_Material_ID"].eq("K3OI")
    & device["HTL_Material_ID"].eq("CIGSe")
].reset_index(drop=True)

save(cigse, "Run48_CIGSe_Check.csv")

# 6. Numerical status counts for primary devices

qc_counts = (
    primary.groupby("status", dropna=False)
    .size()
    .reset_index(name="Count")
    .sort_values("status")
    .reset_index(drop=True)
)

save(qc_counts, "Run48_QC_Counts.csv")

print("\nPrimary numerical status:")
print(qc_counts.to_string(index=False))

# 7. Strategy membership counts

strategy_counts = (
    membership.groupby("Group", dropna=False)
    .size()
    .reset_index(name="Memberships")
    .sort_values("Group")
    .reset_index(drop=True)
)

save(strategy_counts, "Run48_Strategy_Counts.csv")

print("\nStrategy memberships:")
print(strategy_counts.to_string(index=False))

# 8. Compare reconstructed and original outputs

files = {
    "Run48_Anomaly_Overlap.csv": ARCH,
    "Run48_CIGSe_Check.csv": ["ID"],
    "Run48_Device_Audit52.csv": ["ID"],
    "Run48_Primary51.csv": ["ID"],
    "Run48_QC_Counts.csv": ["status"],
    "Run48_Strategy_Counts.csv": ["Group"],
}

report = []

for name, keys in files.items():

    old = pd.read_csv(ORIGINAL / name)
    new = pd.read_csv(OUTPUT / name)

    old = old.sort_values(keys).reset_index(drop=True)
    new = new.sort_values(keys).reset_index(drop=True)

    try:
        assert_frame_equal(
            old,
            new,
            check_dtype=False,
            check_like=True,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12
        )

        status = "PASS"
        details = "Equivalent within numerical tolerance"

    except AssertionError as exc:
        status = "FAIL"
        details = str(exc)

    report.append({
        "File": name,
        "Original_rows": len(old),
        "Reproduced_rows": len(new),
        "Comparison": status,
        "Details": details,
    })

    print(f"{name}: {status}")

    if status == "FAIL":
        print(details)

report = pd.DataFrame(report)

report.to_csv(
    OUTPUT / "Run48_Reproduction_Report.csv",
    index=False
)

print("\n" + "=" * 70)
print(report[
    ["File", "Original_rows",
     "Reproduced_rows", "Comparison"]
].to_string(index=False))

if report["Comparison"].eq("PASS").all():
    print("\nFINAL RESULT: ALL SIX OUTPUTS REPRODUCED")
else:
    print("\nFINAL RESULT: DIFFERENCES REQUIRE REVIEW")
    raise SystemExit(1)

print("=" * 70)
