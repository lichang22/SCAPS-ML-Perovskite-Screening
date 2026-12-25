import os
import pandas as pd
from pathlib import Path

ROOT = Path(os.environ.get("SCAPS_REVISION4_ROOT", str(Path.cwd())))
OUT = ROOT / "Run59/results"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "Run55/data/Run55_P0_Source_Index.csv"
)

targets = {
    "Abs": ["CsSnI3"],
    "ETL": ["C60", "PCBM", "PC61BM", "BCP"],
    "HTL": ["CuI"]
}

summary = []
records = []

print("Dataset shape:", df.shape)

for role, materials in targets.items():

    material_col = f"{role}_Material_ID"
    profile_col = f"{role}_ParamSet_ID"

    print("\n" + "=" * 60)
    print("ROLE:", role)
    print("=" * 60)

    if material_col not in df.columns:
        raise KeyError(material_col)

    for material in materials:

        mask = (
            df[material_col]
            .astype(str)
            .str.strip()
            .str.casefold()
            .eq(material.casefold())
        )

        sub = df.loc[mask].copy()

        n_profiles = (
            sub[profile_col].nunique()
            if profile_col in sub.columns
            else None
        )

        print(
            f"{material:12s} "
            f"Records={len(sub):4d} "
            f"Profiles={n_profiles}"
        )

        summary.append({
            "Role": role,
            "Material": material,
            "Records": len(sub),
            "Profiles": n_profiles
        })

        if not sub.empty:

            sub.insert(0, "Audit_Role", role)
            sub.insert(1, "Audit_Material", material)
            records.append(sub)

            cols = [
                c for c in sub.columns
                if c.startswith(role + "_")
            ]

            print(
                sub[cols]
                .drop_duplicates()
                .head(10)
                .to_string(index=False)
            )

pd.DataFrame(summary).to_csv(
    OUT / "Run59_Material_Coverage.csv",
    index=False
)

if records:
    pd.concat(
        records, ignore_index=True
    ).to_csv(
        OUT / "Run59_Material_Source_Records.csv",
        index=False
    )

print("\nAvailable material IDs:")

for role in ["Abs", "ETL", "HTL"]:
    col = f"{role}_Material_ID"
    print(role, sorted(df[col].dropna().unique()))

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nRun59 material audit completed.")
