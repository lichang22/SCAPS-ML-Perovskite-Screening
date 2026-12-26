from pathlib import Path
import pandas as pd
import re
import hashlib
import difflib
import shutil
import math

BASE = Path("/home/cxli/paper_revision5/Run63")
OUT = BASE / "results/Run63_DB20_P2H"

for d in ["def", "P1_original", "script", "audit", "data"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)

def sha256(data):
    return hashlib.sha256(data).hexdigest()

top = pd.read_csv(BASE / "data/recheck2/database_top20.csv")
src = pd.read_csv(BASE / "audit/Run63_P1_Source_Matches.csv")

assert len(top) == 20
assert top.Master_Row_ID.nunique() == 20
assert len(src) == 20
assert src.Master_Row_ID.nunique() == 20
assert src.Status.eq("MATCHED").all()
assert set(top.Master_Row_ID) == set(src.Master_Row_ID)

src = src.set_index("Master_Row_ID")

rows = []
audits = []
diffs = []

for rank, r in enumerate(top.to_dict("records"), 1):

    mid = r["Master_Row_ID"]
    source = Path(src.loc[mid, "Source_DEF"])
    raw = source.read_bytes()

    assert sha256(raw) == src.loc[mid, "SHA256"]

    run_id = f"R64_{rank:03d}_{mid}_P2H"

    p1_name = f"R64_{rank:03d}_{mid}_P1.def"
    (OUT / "P1_original" / p1_name).write_bytes(raw)

    original = raw.decode("latin1")
    blocks = re.split(r"(?m)(^layer\r?\n)", original)

    assert len(blocks) == 9, (mid, "Unexpected layer count")

    targets = []

    # Interface capture cross sections
    for j in [2, 4]:

        assert "interface properties" in blocks[j], mid

        interface = blocks[j].split(
            "interface properties", 1
        )[1]

        density = re.search(
            r"(?m)^N\s*:\s*(\S+)", interface
        )

        assert density is not None, mid
        assert float(density[1]) > 0, mid

        for field in [
            "sigma_nleft",
            "sigma_nright",
            "sigma_pleft",
            "sigma_pright"
        ]:
            targets.append(
                (j, field, 1e-19, [0], 1e4, "cm2")
            )

    # Absorber bulk defect density
    targets += [
        (4, "Nt(uniform)", 1e22, [0, 5, 6], 1e-6, "cm-3"),
        (4, "Nleft", 1e22, [0], 1e-6, "cm-3"),
        (4, "Nright", 1e22, [0], 1e-6, "cm-3")
    ]

    for j, field, floor, indices, scale, unit in targets:

        pattern = (
            r"(?m)^(" + re.escape(field)
            + r"\s*:[ \t]*)([^\r\n]+)"
        )

        matches = list(re.finditer(pattern, blocks[j]))

        assert len(matches) == 1, (mid, j, field)

        match = matches[0]
        body = match[2]
        tokens = list(re.finditer(r"\S+", body))

        for i in reversed(indices):

            token = tokens[i]
            old = float(token[0])

            assert math.isfinite(old) and old >= 0

            new = max(old, floor)

            # Preserve original text when no increase is required.
            if new > old:
                body = (
                    body[:token.start()]
                    + f"{new:.6e}"
                    + body[token.end():]
                )

            audits.append({
                "Rank": rank,
                "Master_Row_ID": mid,
                "Run_ID": run_id,
                "Section": j,
                "Field": field,
                "Token_Index": i,
                "Unit": unit,
                "P1_value": old * scale,
                "P2H_value": new * scale,
                "Floor": floor * scale,
                "Changed": new > old
            })

        blocks[j] = (
            blocks[j][:match.start(2)]
            + body
            + blocks[j][match.end(2):]
        )

    modified = "".join(blocks)

    changes = list(difflib.unified_diff(
        original.splitlines(),
        modified.splitlines(),
        fromfile=p1_name,
        tofile=run_id + ".def",
        n=0
    ))

    allowed = {t[1] for t in targets}

    for line in changes:
        if line.startswith(("+", "-")):
            if not line.startswith(("+++", "---")):
                field = line[1:].split(":")[0].strip()
                assert field in allowed, (mid, field)

    diffs.extend(changes)

    data = modified.encode("latin1")
    def_name = run_id + ".def"

    (OUT / "def" / def_name).write_bytes(data)

    rows.append({
        **r,
        "Rank": rank,
        "Run_ID": run_id,
        "Mode": "P2H",
        "Source_DEF": str(source),
        "P1_DEF_File": p1_name,
        "P1_DEF_SHA256": sha256(raw),
        "DEF_File": def_name,
        "DEF_SHA256": sha256(data),
        "P2H_Abs_log10_Nt_floor": 16,
        "Nominal_V2": 1.4,
        "IV_File": run_id + "_V14.iv",
        "TXT_File": run_id + "_V14.txt"
    })

    print(f"{rank:02d} {mid} -> {def_name} OK")

manifest = pd.DataFrame(rows)
audit = pd.DataFrame(audits)

assert len(manifest) == 20
assert len(audit) == 260
assert audit.groupby("Master_Row_ID").size().eq(13).all()
assert (audit.P2H_value >= audit.P1_value).all()
assert (audit.P2H_value >= audit.Floor).all()

manifest.to_csv(
    OUT / "Run63_Simulation_Manifest.csv", index=False
)

audit.to_csv(
    OUT / "audit/Run63_Parameter_Audit.csv", index=False
)

(OUT / "audit/Run63_DEF_Diff.txt").write_text(
    "\n".join(diffs), encoding="utf-8"
)

summary = audit.groupby(
    ["Section", "Field", "Unit", "Floor"]
).agg(
    Checks=("Changed", "size"),
    Changed=("Changed", "sum"),
    P1_min=("P1_value", "min"),
    P2H_min=("P2H_value", "min"),
    P2H_max=("P2H_value", "max")
).reset_index()

summary.to_csv(
    OUT / "audit/Run63_Parameter_Summary.csv",
    index=False
)

def make_script(records, filename, v2=1.4, step=0.02):

    suffix = f"V{round(v2 * 10)}"
    text = ""

    for r in records:

        n = r["Run_ID"]

        text += (
            "clear simulations\n"
            f"load definitionfile {n}.def\n"
            "action iv.startV 0\n"
            f"action iv.stopV {v2}\n"
            f"action iv.increment {step}\n"
            "action iv.stopafterVoc 1\n"
            "action iv.checkaction 1\n"
            "action cv.checkaction 0\n"
            "action cf.checkaction 0\n"
            "action qe.checkaction 0\n"
            "calculate singleshot\n"
            f"save results.iv {n}_{suffix}.iv\n"
            "get characteristics.voc xvalue\n"
            "get characteristics.jsc yvalue\n"
            "get characteristics.ff zvalue\n"
            "get characteristics.eta uvalue\n"
            f"save scriptvariables {n}_{suffix}.txt\n\n"
        )

    (OUT / "script" / filename).write_bytes(
        text.replace("\n", "\r\n").encode("ascii")
    )

# Pilot and subsequent batches: exactly 20 devices.
make_script(rows[:3], "Run64_Pilot3_V14.script")
make_script(rows[3:10], "Run64_Batch02_7_V14.script")
make_script(rows[10:15], "Run64_Batch03_5_V14.script")
make_script(rows[15:], "Run64_Batch04_5_V14.script")

# Individual scripts for recovery if a batch hangs.
for r in rows:
    make_script(
        [r],
        r["Run_ID"] + "_V14.script"
    )

for name in [
    "database_top20.csv",
    "database1405.csv",
    "ml25.csv",
    "sq_reference.csv"
]:
    shutil.copy2(
        BASE / "data/recheck2" / name,
        OUT / "data" / name
    )

shutil.copy2(
    BASE / "audit/Run63_P1_Source_Matches.csv",
    OUT / "audit/Run63_P1_Source_Matches.csv"
)

shutil.copy2(
    Path(__file__),
    OUT / Path(__file__).name
)

checksums = []

for p in sorted(OUT.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS.txt":
        checksums.append(
            f"{sha256(p.read_bytes())}  {p.relative_to(OUT)}"
        )

(OUT / "SHA256SUMS.txt").write_text(
    "\n".join(checksums) + "\n",
    encoding="utf-8"
)

print("\n========== Parameter summary ==========")
print(summary.to_string(index=False))

print("\n========== FINAL CHECK ==========")
print("Original P1 DEF:", len(list((OUT/"P1_original").glob("*.def"))))
print("New P2H DEF:", len(list((OUT/"def").glob("*.def"))))
print("Parameter checks:", len(audit))
print("Parameters increased:", int(audit.Changed.sum()))
print("Parameters unchanged:", int((~audit.Changed).sum()))
print("P2H floor checks: PASS")
print("Output:", OUT)
