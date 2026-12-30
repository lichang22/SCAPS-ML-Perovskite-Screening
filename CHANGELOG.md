# Changelog

## v1.7.0 — 2026-12-30

- Added the recheck7 supplementary code archive and extended Dataset S11 for the eighth manuscript revision.
- Corrected the material parameters of RbGeBr3 and Sr3NCl3 according to literature evidence.
- Incorporated recovered layer definitions and repeated P3 screening under the corrected material-parameter settings.
- Updated comparisons between multi-round machine-learning screening, model-free local search and database-ranking controls.
- The corrected mean PCE values for the best 20 devices were 25.20% for multi-round ML screening, 25.19% for model-free local search and 24.30% for the database-ranking control.
- The statistical comparison between multi-round ML screening and model-free local search yielded p = 0.80. This result does not establish statistical equivalence between the two procedures.
- Added FTO electron-affinity sensitivity assessments.
- Corrected the historical ETL label In2P3 to In2S3 following inspection of the original SCAPS-1D device definition. The corrected master database retains all 10,011 historical configurations, including 12 entries with the corrected In2S3 label, without changing their original numerical values.
- Added corrected database records, normalized tables, identifier mappings, verification records and reproducibility documentation.
- The corrected P3 results in recheck7 supersede the corresponding results in recheck6. Earlier records and unaffected raw simulation curves remain available for historical traceability and reproduction.
- Extended Dataset S11 through `Dataset_S11_Recheck7_Increment_v1.7.0.zip`; no new Dataset S12 was introduced.
- Added `README_Revision8.md` and `Revision8_audit.json` to document the incremental supplement and its local integrity and naming checks.
- Updated the current dataset citation to https://doi.org/10.5281/zenodo.25756474.
- New supplementary code is distributed as `Revision8_GitHub_Increment_v1.7.0.zip` in the [release assets](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.7.0).
- This release is an incremental supplement rather than a standalone reproduction bundle. Earlier releases, archived simulation curves and the original computational environment remain necessary.
- All reported photovoltaic performance values generated in this study are computational simulation results rather than experimental measurements. Local integrity and naming checks do not constitute independent reproduction of the scientific calculations.
- Third-party publication PDFs are not redistributed in the new supplement.

## v1.6.0 — 2026-12-28

- Added the recheck3–recheck6 supplementary code archive and Dataset S11.
- Added Auger-recombination and doping-constraint assessments, database-wide P2-H/P3 recalculations, multi-round ML screening and model-free local-search comparisons.
- Updated Ag and ITO contact-source attributions without changing their numerical values.
- Included the sampling audit (1,500 target configurations, 1,442 retained pairs and 58 exclusions). Seed 42 applies to template-compatible expansion; the initial random-selection implementation remains unavailable.
- Updated the current dataset citation to https://doi.org/10.5281/zenodo.25717132.
- The new S11 archive consolidates the relevant revision 6 incremental records; earlier releases remain accessible.
- New supplementary code is distributed as `Revision7_GitHub_v1.6.0.zip` in the [release assets](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.6.0).

## Previous releases

| Version | Summary |
| --- | --- |
| [v1.5.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.5.0) | Revision 6: recheck3, Ye 500 nm and Prabhu benchmarking, contact evidence. |
| [v1.4.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.4.0) | Revision 5: database Top20 controls and corrected external benchmarks. |
| [v1.3.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.3.0) | Revision 4: matched random controls and external numerical comparisons. |
| [v1.2.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.2.0) | Revision 3: architecture auditing and P2-H sensitivity. |
| [v1.1.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.1.0) | Revision 2: robustness and validation. |
| [v1.0.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.0.0) | Original code and datasets S1–S7. |

Historical details are available in the corresponding release notes. This changelog summarizes releases rather than documenting every historical commit.
