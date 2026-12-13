# SCAPS-ML-Perovskite-Screening

Private working archive — not a final publication release.

Machine-learning screening of perovskite and antiperovskite solar-cell configurations using SCAPS-1D, material-grouped validation, physical-limit checks and paired radiative-recombination simulations. All photovoltaic targets are simulated, not measured.

## Contents

- `01_database/`: Dataset S1 is the original, unmodified `SCAPS_ML_Master_Dataset_v1.csv` (10,011 rows); Dataset S2 draft contains 152 distinct role-specific material parameter sets (79 absorber, 32 ETL, 41 HTL). Literature sources still require verification. The data dictionary documents all original columns.
- `02_machine_learning/`: original R22, R24, R28 and R29 source scripts and selected outputs.
- `03_candidate_screening/`: original R26, R27, R30 and R31 scripts and selected outputs.
- `04_SCAPS_simulations/`: sensitivity preparation and result collection scripts. Device and raw-output archives remain to be added after review.
- `05_database_reconstruction/`: generation code, audits and interim 1,176 P0/P1 pairs, not the final training dataset.
- `06_retrained_models/`: pending Run32–36.
- `07_figures/`: available selected plotting scripts, not a complete figure archive.

## Reproduction status

The historical scripts are preserved without changes. Several assume original filenames, working directories, model manifests and previous output folders. They cannot yet be run end-to-end from this directory structure alone. R22 requires the original family-specific deduplicated CSVs and combined CSV. Use the original server environment and original relative paths, or prepare a tested portable runner before release. `requirements.txt` records known Run28 versions only. `ARCHIVE_CHECKLIST.md` lists missing inputs and release checks.

SCAPS-1D is separately obtained from its provider; it is not redistributed here. The code and data are not yet assigned a public license. Author list, contributions, archival DOI and release permissions must be confirmed before public release. No DOI or license is asserted at this stage.
