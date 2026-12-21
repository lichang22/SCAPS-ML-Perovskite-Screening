
# Release v1.1.0

## Overview

This release documents the additional validation and robustness analyses conducted during the second revision of the manuscript on leakage-aware and physics-constrained machine-learning screening of perovskite and antiperovskite solar cells based on SCAPS-1D simulations.

The original v1.0.0 workflow and Datasets S1–S7 are retained for historical traceability and reproducibility.

## New analyses

| Directory | Description |
| --- | --- |
| Run42 | Bootstrap confidence intervals and paired model-error comparisons |
| Run43 | Physical diagnostics of 37 persistent voltage-flagged configurations |
| Run44 | Matched-label learning after voltage-flag exclusion, using 1,405 configurations |
| Run45 | Three-level non-radiative recombination sensitivity analysis |
| Run46 | P2 SCAPS-1D back-validation of 40 devices |
| Run47 | Paired P1–P2 statistical comparisons and screening robustness analysis |
| Figure10 | Visualization of P1–P2 back-validation results |

## Main scientific updates

- Bootstrap uncertainty estimates are provided for screening performance and paired model-error comparisons.
- Thirty-seven persistent voltage-flagged configurations are investigated using numerical and physical diagnostics.
- The original matched dataset of 1,442 configurations is retained, while 1,405 configurations are used for the filtered matched-label learning analysis.
- The original candidate-screening models are retained for screening and back-validation comparisons.
- Additional non-radiative recombination constraints are examined using three sensitivity levels.
- Forty devices are simulated under P2, including 38 strictly accepted devices used for the formal paired comparison and two additional representative devices.
- The screening advantage is reassessed under the additional non-radiative constraints.

The P2 constraints are exploratory sensitivity settings rather than experimentally calibrated loss parameters. The simulations do not establish the practical attainability of the predicted device efficiencies.

## Supporting datasets

The associated supplementary datasets are publicly available from Zenodo.

- Dataset version: 1.1.0
- Dataset scope: S1–S8
- Version-specific DOI: https://doi.org/10.5281/zenodo.25486464
- Previous dataset version: https://doi.org/10.5281/zenodo.25148012

The original Datasets S1–S7 are retained in:

`Supplementary_Datasets_S1-S7.zip`

The additional revision 2 analyses are archived in:

`Dataset_S8_Additional_Validation_and_Robustness.zip`

Dataset S8 contains additional analysis records, simulation definitions, available raw outputs, machine-learning results, statistical comparisons, documentation and file-integrity information.

## File integrity and historical records

The root-level `FILE_MANIFEST.tsv` is a historical archive manifest documenting files included during the earlier repository preparation stage.

It is retained for traceability and is not a comprehensive checksum manifest of the current v1.1.0 repository. Files subsequently added or modified may not be represented by its original entries or checksums.

The original standalone dataset index, data dictionary, README and validation report describe Datasets S1–S7.

Dataset S8 contains its own README and `FILE_MANIFEST.csv` within the corresponding ZIP archive.

The GitHub release tag identifies the corresponding versioned repository snapshot.

## Reproduction

See the following documentation:

- [Main README](../README.md)
- [Revision 2 workflow](../README_revision2.md)
- [Original release checklist](RELEASE_CHECKLIST.md)

Use explicit input and output paths when running the archived scripts. Historical paths may require local configuration.

SCAPS-1D is separate third-party software and must be obtained from its provider.

The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw simulation and prediction files are not included in the public archive.

Complete end-to-end reproduction of every historical experiment is therefore not guaranteed.

## Licensing

- Original authorized research code: MIT License.
- Supporting datasets: Creative Commons Attribution 4.0 International (CC BY 4.0).

Third-party materials remain subject to their respective rights and licenses.

See [LICENSE](../LICENSE) for the code license.

## Citation

Please cite the corresponding software release, versioned Zenodo dataset and associated manuscript when using these materials.

Software repository:

https://github.com/lichang22/SCAPS-ML-Perovskite-Screening

Versioned dataset:

https://doi.org/10.5281/zenodo.25486464

All reported photovoltaic performance values are computational simulation results rather than experimental measurements.
