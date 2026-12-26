import csv
import hashlib
import shutil
from pathlib import Path

src = Path("Run55/data/Run55_P0_Source_Index.csv")
root = Path("Run55/data/Source_DEF")
out = Path("Run60/EXP10/data")
out.mkdir(parents=True, exist_ok=True)

with src.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

targets = [
    ("Abs", "CsSnI3"),
    ("ETL", "PCBM"),
    ("HTL", "CFTS")
]

files = {}
for p in root.rglob("*.def"):
    files.setdefault(p.name, []).append(p)

selected = []

for role, material in targets:
    matches = [
        r for r in rows
        if r[f"{role}_Material_ID"].strip() == material
    ]

    print("=" * 60)
    print("Role:", role)
    print("Material:", material)
    print("Available records:", len(matches))

    assert matches, f"No donor: {material}"

    row = min(matches, key=lambda r: r["Master_Row_ID"])

    name = Path(row["DEF_File"]).name
    expected = row["DEF_SHA256"].strip().lower()

    candidates = files.get(name, [])

    valid = [
        p for p in candidates
        if hashlib.sha256(p.read_bytes()).hexdigest() == expected
    ]

    assert valid, f"DEF missing or SHA256 mismatch: {name}"

    donor = valid[0]
    dest = out / f"{role}_{material}_{name}"
    shutil.copy2(donor, dest)

    selected.append({
        "Donor_Role": role,
        "Extracted_DEF": dest.name,
        "SHA256_Check": "PASS",
        **row
    })

    print("Master_Row_ID:", row["Master_Row_ID"])
    print("ParamSet:", row[f"{role}_ParamSet_ID"])
    print("DEF:", dest.name)
    print("SHA256: PASS")

path = out / "EXP10_Selected_Donors.csv"

with path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows(selected)

print("=" * 60)
print("Selected donors:", len(selected))
print("Donor extraction: PASS")
