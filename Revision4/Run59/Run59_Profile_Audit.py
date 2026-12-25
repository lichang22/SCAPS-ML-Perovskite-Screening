import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("SCAPS_REVISION4_ROOT", str(Path.cwd())))
OUT = ROOT / "Run59/results"

df = pd.read_csv(
    ROOT / "Run55/data/Run55_P0_Source_Index.csv"
)

targets = {
    "Abs": ["CsSnI3"],
    "ETL": ["C60", "PCBM"],
    "HTL": ["CuI"]
}

profiles = []
donors = []

for role, materials in targets.items():

    material_col = f"{role}_Material_ID"
    profile_col = f"{role}_ParamSet_ID"

    cols = [
        material_col,
        profile_col,
        f"{role}_Eg_eV",
        f"{role}_Chi_eV",
        f"{role}_Eps_r",
        f"{role}_mu_n",
        f"{role}_mu_p"
    ]

    sub = df[
        df[material_col].isin(materials)
    ].copy()

    print("\n" + "=" * 70)
    print(role)
    print("=" * 70)

    for (material, profile), g in sub.groupby(
        [material_col, profile_col]
    ):

        g = g.sort_values("Master_Row_ID")

        unique = g[cols].drop_duplicates()

        if len(unique) != 1:
            raise ValueError(
                f"Inconsistent profile: {role}, "
                f"{material}, {profile}"
            )

        row = g.iloc[0]

        doping_col = (
            f"{role}_log10_ND"
            if role == "ETL"
            else f"{role}_log10_NA"
        )

        record = {
            "Role": role,
            "Material": material,
            "ParamSet_ID": profile,
            "Records": len(g),
            "Eg_eV": row[f"{role}_Eg_eV"],
            "Chi_eV": row[f"{role}_Chi_eV"],
            "Eps_r": row[f"{role}_Eps_r"],
            "mu_n": row[f"{role}_mu_n"],
            "mu_p": row[f"{role}_mu_p"],
            "Ionization_Potential_eV":
                row[f"{role}_Eg_eV"]
                + row[f"{role}_Chi_eV"],
            "Thickness_min_nm":
                g[f"{role}_Thickness_nm"].min(),
            "Thickness_max_nm":
                g[f"{role}_Thickness_nm"].max(),
            "Doping_log10_min": g[doping_col].min(),
            "Doping_log10_max": g[doping_col].max(),
            "Nt_log10_min":
                g[f"{role}_log10_Nt"].min(),
            "Nt_log10_max":
                g[f"{role}_log10_Nt"].max(),
            "Donor_Master_Row_ID":
                row["Master_Row_ID"],
            "Donor_DEF_File": row["DEF_File"],
            "Donor_DEF_SHA256": row["DEF_SHA256"]
        }

        profiles.append(record)

        donor = row.to_dict()
        donor["Audit_Role"] = role
        donor["Audit_Material"] = material
        donor["Audit_ParamSet_ID"] = profile
        donors.append(donor)

result = pd.DataFrame(profiles)

result.to_csv(
    OUT / "Run59_All_Material_Profiles.csv",
    index=False
)

pd.DataFrame(donors).to_csv(
    OUT / "Run59_Representative_DEF_Donors.csv",
    index=False
)

print("\nFULL PROFILE SUMMARY\n")

print(result[[
    "Role", "Material", "ParamSet_ID",
    "Records", "Eg_eV", "Chi_eV",
    "Eps_r", "mu_n", "mu_p",
    "Ionization_Potential_eV"
]].to_string(index=False))

print("\nTotal profiles:", len(result))

assert len(result) == 8, "Unexpected profile count"

print("\nRun59 profile audit completed.")
