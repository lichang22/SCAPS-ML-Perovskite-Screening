# Run48: Architecture overlap audit

This run examines whether the material architectures
associated with the 37 excluded voltage-flagged records
overlap with the selected screening candidates.

## Input data

- Run36 simulation manifest
- Run36 numerical quality-control results
- Run36 selection membership records
- Run43 anomaly manifest
- Run44 exclusion manifest
- Original and P1 matched datasets

## Reproduction

Run from the Run48 directory:

    python3 scripts/Run48_Architecture_Audit.py

The Python script was retrospectively reconstructed
during preparation of release v1.2.0.

The original audit results are preserved in:

    results/Run48_Audit_Results/

Reconstructed results and the comparison report
are written to:

    results/Run48_Reproduced/

The script compares the six reconstructed audit
tables with the archived original tables.

The architecture comparison uses exact ETL,
absorber and HTL material identifiers.

Absence of direct architecture overlap does not
establish absence of indirect effects on the
original surrogate-model predictions.
