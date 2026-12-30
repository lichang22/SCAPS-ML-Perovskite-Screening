# Archive Checklist and Reproducibility Status

Last updated: 2026-12-30

Current release: v1.7.0 (Eighth manuscript revision)

## 1. Public archives

- [x] GitHub release v1.7.0 published.
- [x] Zenodo dataset version 1.7.0 published.
- [x] Supplementary Datasets S1–S11 archived.
- [x] README.md updated.
- [x] CITATION.cff updated.
- [x] CHANGELOG.md updated.
- [x] Historical FILE_MANIFEST.tsv format restored.

Code release:
https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.7.0

Dataset release:
https://doi.org/10.5281/zenodo.25756474

## 2. Eighth manuscript revision

The revision extends Dataset S11 rather than introducing a new Dataset S12.

The archived updates include:

- Material-parameter corrections for RbGeBr3 and Sr3NCl3.
- Recovered layer definitions and corrected P3 screening results.
- Updated multi-round machine-learning screening and model-free local-search comparisons.
- FTO electron-affinity sensitivity assessments.
- Correction of the historical ETL label In2P3 to In2S3.
- Corrected database records and identifier mappings.
- Available computational scripts, simulation records and verification documentation.

The corrected master database retains 10,011 historical configurations, including 12 entries with the corrected In2S3 label. The naming correction does not change their original numerical values.

## 3. Revision-specific files

### GitHub release assets

- `Revision8_GitHub_Increment_v1.7.0.zip`
- `README_Revision8.md`
- `Revision8_audit.json`

### Zenodo supplementary files

- `Dataset_S11_Recheck7_Increment_v1.7.0.zip`
- `Dataset_S11_Revision7_v1.6.0.zip`
- Earlier supplementary dataset archives and associated documentation.

## 4. Historical records

The corrected P3 results in recheck7 supersede the corresponding results in recheck6.

Earlier releases, original executed scripts and unaffected raw simulation curves are retained for historical traceability.

The root-level `FILE_MANIFEST.tsv` describes the initial repository archive and its original file checksums. It is not a complete inventory or checksum verification of the current repository.

Revision-specific documentation and verification records are supplied through the corresponding release assets.

## 5. Reproducibility limitations

The v1.7.0 incremental supplement is not a standalone reproduction bundle. Earlier releases, archived simulation curves and the original computational environment remain necessary.

The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw simulation and prediction files are not included in the public archive.

SCAPS-1D must be obtained separately from its official distribution source.

Local file-integrity and naming checks do not constitute independent reproduction of the scientific calculations.

All reported photovoltaic performance values are simulation-derived rather than experimental measurements.

## 6. Preservation and licensing

- Preserve original executed scripts and simulation records.
- Retain historical releases and version-specific identifiers.
- Distinguish corrected results from superseded historical results.
- Preserve available environment and dependency records.
- Respect applicable third-party intellectual property rights.

Original authorized research code is licensed under MIT. The Zenodo datasets are distributed under CC BY 4.0, subject to applicable third-party rights.

Third-party publication PDFs are not redistributed in the new supplement.

## 7. Citation

Please cite the version-specific GitHub release, the corresponding Zenodo dataset DOI and the associated manuscript when bibliographic information becomes available.

See `CITATION.cff`, `README.md` and `CHANGELOG.md` for additional information.
