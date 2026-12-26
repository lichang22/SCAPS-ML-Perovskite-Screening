import os
from pathlib import Path
import hashlib
import pandas as pd

BASE = Path(os.environ.get("SCAPS_REVISION4_ROOT", str(Path.cwd()))) / "Run55"
DATA = BASE / "data"
OUT = BASE / "results"
DEF = DATA / "Source_DEF" / "def"

OUT.mkdir(exist_ok=True)

source = pd.read_csv(DATA / "Run55_P0_Source_Index.csv")
history = pd.read_csv(DATA / "Run36_Layer_sources.csv")

source["Master_Row_ID"] = source["Master_Row_ID"].astype(str)
history["Donor_Master_Row_ID"] = (
    history["Donor_Master_Row_ID"].astype(str)
)

# Verify source files
verified = []

for _, r in source.iterrows():
    p = DEF / Path(r["DEF_File"]).name

    ok = (
        p.is_file()
        and hashlib.sha256(p.read_bytes()).hexdigest()
        == str(r["DEF_SHA256"]).strip().lower()
    )

    verified.append(ok)

source["Hash_verified"] = verified

print("=" * 72)
print("Run55 historical donor rule audit")
print("=" * 72)
print("Source rows:", len(source))
print("Verified source rows:", sum(verified))
print("Historical layer records:", len(history))

source = source[source["Hash_verified"]].copy()

records = []

for _, h in history.iterrows():

    role = h["Role"]
    material = h["Material"]
    paramset = h["ParamSet"]
    actual = h["Donor_Master_Row_ID"]

    candidates = source[
        (source[f"{role}_Material_ID"] == material)
        & (source[f"{role}_ParamSet_ID"] == paramset)
    ].copy()

    if candidates.empty:
        records.append({
            "Run_ID": h["Run_ID"],
            "Role": role,
            "Material": material,
            "ParamSet": paramset,
            "Actual_donor": actual,
            "Candidate_count": 0,
            "Actual_found": False
        })
        continue

    ids = candidates["Master_Row_ID"].tolist()
    ordered = sorted(ids)

    actual_rows = candidates[
        candidates["Master_Row_ID"] == actual
    ]

    actual_hash_match = (
        not actual_rows.empty
        and actual_rows["DEF_SHA256"]
        .astype(str)
        .str.lower()
        .eq(str(h["Donor_DEF_SHA256"]).lower())
        .any()
    )

    records.append({
        "Run_ID": h["Run_ID"],
        "Role": role,
        "Material": material,
        "ParamSet": paramset,
        "Actual_donor": actual,
        "Candidate_count": len(candidates),
        "Actual_found": actual in ids,
        "Actual_hash_match": actual_hash_match,
        "First_source_row": ids[0],
        "Last_source_row": ids[-1],
        "Minimum_ID": ordered[0],
        "Maximum_ID": ordered[-1],
        "Match_first": actual == ids[0],
        "Match_last": actual == ids[-1],
        "Match_min_ID": actual == ordered[0],
        "Match_max_ID": actual == ordered[-1],
        "Historical_selected_count": h["Selected_donor_count"]
    })

audit = pd.DataFrame(records)

audit.to_csv(
    OUT / "Run55_Historical_Donor_Rule_Audit.csv",
    index=False
)

print("\nHistorical donor coverage:")
print(audit["Actual_found"].value_counts())

print("\nHistorical donor hash agreement:")
print(audit["Actual_hash_match"].value_counts())

print("\nCandidate selection rule agreement:")

rules = [
    "Match_first",
    "Match_last",
    "Match_min_ID",
    "Match_max_ID"
]

for rule in rules:
    n = audit[rule].eq(True).sum()
    total = len(audit)
    print(f"{rule:20s}: {n}/{total} ({100*n/total:.2f}%)")

print("\nHistorical donor consistency by profile:")

profile = (
    history.groupby(
        ["Role", "Material", "ParamSet"],
        dropna=False
    )
    .agg(
        Layer_instances=("Run_ID", "size"),
        Unique_donors=("Donor_Master_Row_ID", "nunique")
    )
    .reset_index()
)

profile.to_csv(
    OUT / "Run55_Historical_Profile_Consistency.csv",
    index=False
)

print("Unique historical profiles:", len(profile))

multiple = profile[profile["Unique_donors"] > 1]

print("Profiles using multiple donors:", len(multiple))
print(multiple.to_string(index=False))

print("\nSource index columns:")
print(source.columns.tolist())

print("\nHISTORICAL DONOR RULE AUDIT FINISHED")
