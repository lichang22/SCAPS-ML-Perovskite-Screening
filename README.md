# SCAPS-ML-Perovskite-Screening

Research software for investigating the effects of incomplete recombination physics and high-doping assumptions on simulation-derived labels, machine-learning-assisted screening and optimization of perovskite and antiperovskite solar cells.

**Current code release: [v1.7.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.7.0)** (2026-12-30)  
**Current data release: [1.7.0, Datasets S1–S11](https://doi.org/10.5281/zenodo.25756474)**  
Code: MIT; data: CC BY 4.0, subject to applicable third-party rights.

> For the eighth manuscript revision, download the manually uploaded `Revision8_GitHub_Increment_v1.7.0.zip` from the release assets, together with the earlier release packages and required Zenodo archives. This is an incremental supplement, not a standalone reproduction bundle. Automatically generated source-code archives reflect the tagged repository commit and are not a substitute for the supplementary code packages.

## Scope and principal findings

The original database comprises 10,011 SCAPS-1D device configurations, 75 absorber materials, and three material families (A3BX3, A3BX and ABX3). The study includes 152 audited material-parameter profiles, 1,442 paired physical reconstructions, grouped machine-learning validation, model interpretation, screening, back-validation and parameter sensitivity. In the original Dataset S2 audit, 76 of the 152 profiles matched all five fixed numerical descriptors in the literature; numerical agreement does not prove historical provenance or experimental validity. This historical count has not been reassessed after the recheck7 corrections. The final evidence-filtered ablation contains 150,108 PCE out-of-fold prediction records.

The seventh revision examines the consequences of incomplete recombination losses and high absorber doping for the reliability of machine-learning screening. With additional recombination and doping constraints, multi-round ML screening and model-free local search yielded comparable simulated efficiencies. This is a conditional computational finding, not evidence that ML is universally ineffective or that the simulated efficiencies are experimentally attainable.

## Revision 8 (v1.7.0)

The new code asset is [`Revision8_GitHub_Increment_v1.7.0.zip`](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/download/v1.7.0/Revision8_GitHub_Increment_v1.7.0.zip). The corresponding Zenodo archive, `Dataset_S11_Recheck7_Increment_v1.7.0.zip`, extends Dataset S11 rather than introducing Dataset S12.

- Corrected material parameters of RbGeBr3 and Sr3NCl3 according to literature evidence.
- Incorporated recovered layer definitions and repeated P3 screening.
- Updated comparisons between multi-round ML screening, model-free local search and database-ranking controls.
- Added FTO electron-affinity sensitivity assessments.
- Corrected the historical ETL label In2P3 to In2S3 after inspection of the original SCAPS-1D device definition. The corrected master database retains 10,011 historical configurations, including 12 entries with the corrected label. This naming correction does not alter numerical values or replace historical simulation labels with corrected P3 outputs.
- Added corrected database records, identifier mappings, verification records and reproducibility documentation.

| Screening strategy | Mean simulated PCE of the best 20 (%) |
| --- | ---: |
| Multi-round ML screening (new devices) | 25.20 |
| Model-free local search (new devices) | 25.19 |
| Database-ranking control (database configurations) | 24.30 |

The ML versus model-free local-search comparison yielded p = 0.80. This does not establish a statistically significant ML advantage or demonstrate equivalence. All reported performance values are simulation-derived, not experimental measurements.

The corrected P3 results in recheck7 supersede those in recheck6. Earlier records remain available for historical traceability, including unaffected raw simulation curves reused in recheck7. Original executed scripts and simulation records are preserved; optional name-corrected definitions are not inputs to the original executed runs.

The release includes `README_Revision8.md` and `Revision8_audit.json`. Local integrity and naming checks do not constitute independent reproduction of the scientific calculations.

## Revision 7 (v1.6.0) — historical release

The new code asset is [`Revision7_GitHub_v1.6.0.zip`](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/download/v1.6.0/Revision7_GitHub_v1.6.0.zip). Dataset S11 is distributed through the corresponding Zenodo record. The relevant revision 6 incremental archive is consolidated into S11 in data version 1.6.0; the previous version remains independently accessible.

The following paths refer to the extracted supplementary **release asset**, not necessarily to directories in the main branch.

| Path | Contents |
| --- | --- |
| `recheck3/` | Database-ranking and random-control comparisons, Ye 500 nm absorber simulations and Prabhu benchmark rerun |
| `recheck4/` | External-dataset assessment, P2-H reconstructions of 1,405 configurations and 20 additional candidates |
| `recheck5/` | Repeated P2-H ML screening, attribution, robustness, selection and simulation records |
| `recheck6/` | Database-wide P2-H/P3 analyses, doping constraints, headroom and model-free local search |
| `sampling_audit/` | Historical sampling evidence, original and retained manifests, exclusions and audit scripts |
| `Parameter_Evidence.csv` | Updated contact-parameter source documentation |
| `README.md`, `CHANGELOG.md`, `SHA256SUMS.txt` | Package documentation and integrity information |

The Ag rear-contact work function remains 4.26 eV, a modeling assumption independently supported by Mujahid et al. (2026), Section 3.1.3, DOI: [10.1039/D6RA04398D](https://doi.org/10.1039/D6RA04398D). Its original source is unresolved. Prabhu (2026), Fig. 1b, reports 4.3 eV for Ag and supports the 4.70 eV ITO value (DOI: [10.1016/j.rineng.2026.114043](https://doi.org/10.1016/j.rineng.2026.114043)). The source correction does not change simulated parameter values. These contact values are not measurements of the Ye device.

The sampling records document 1,500 target configurations, 1,442 retained pairs and 58 exclusions. A fixed seed of 42 is documented for template-compatible expansion, not for the unrecovered original random-selection implementation. The reconstructed set should not be described as an unrestricted simple random sample of the entire database.

## Repository layout and historical materials

Earlier repository directories and files are retained for traceability. Use the version-specific supplementary release assets for revisions 7 and 8 and the relevant historical directories for earlier analyses.

| Path | Purpose |
| --- | --- |
| `01_database/`–`07_figures/` | Historical working records |
| [data_index/](data_index/) | S1–S7 index and dictionary |
| [release_notes/](release_notes/) | Original release checks and suggested ignore configuration |
| [analysis/](analysis/) | Original analysis scripts |
| [figures/](figures/) | Plotting scripts and small inputs |
| `Run42/`–`Run47/` | Revision 2 analyses |
| [Figure10/](Figure10/) | Paired P1/P2 plots |
| [README_revision2.md](README_revision2.md) | Revision 2 instructions |
| [Revision3/](Revision3/) | Architecture audit and P2-H analyses |
| [Revision4/](Revision4/) | Random-control and numerical benchmarking workflows |
| [Revision5/](Revision5/) | Database-ranking control and corrected benchmarks |
| [Revision6/](Revision6/) | Historical recheck3 and contact-source correction |
| [requirements-training.txt](requirements-training.txt) | Recorded training dependencies |
| [requirements-figures.txt](requirements-figures.txt) | Plotting dependencies |
| [CITATION.cff](CITATION.cff) | Citation metadata |
| [LICENSE](LICENSE) | Research-code license |

Historical intermediate reconstructions (including the 1,176-pair stage) are not the final 1,442-pair set. The 1,405-configuration filtered set excludes 37 voltage-flagged configurations and serves a distinct matched-label learning analysis. Earlier candidate-screening models and labels should not be conflated with the filtered models. Historical figure identifiers may differ from those in the current manuscript; the aligned Fig12/Fig14 versions and SI heatmap records remain available.

## Supporting datasets

| Dataset | Content |
| --- | --- |
| S1 | Original simulation database |
| S2 | Literature numerical-evidence audit |
| S3 | Matched physical reconstructions |
| S4 | ML predictions, grouped validation and interpretation |
| S5 | Candidate screening and rankings |
| S6 | SCAPS-1D back-validation and numerical verification |
| S7 | Parameter sensitivity and evidence-filtered ablation |
| S8 | Additional robustness and validation (revisions 2–3) |
| S9 | Setting-matched random control, numerical benchmark and Table S47 records |
| S10 | Database Top20, Ye experimental-reference comparison and corrected Hossain benchmark |
| S11 | recheck3–recheck7, recombination and doping assessments, ML/local-search comparisons, sampling audit, material-parameter corrections and screening revalidation |

The current [Zenodo record](https://doi.org/10.5281/zenodo.25756474) contains:

- `Supplementary_Datasets_S1-S7.zip`
- `Dataset_S8_Additional_Validation_and_Robustness.zip`
- `Dataset_S8_Revision3_v1.2.0.zip`
- `Dataset_S9_Revision4_v1.3.0.zip`
- `Dataset_S10_Revision5_v1.4.0.zip`
- `Dataset_S11_Revision7_v1.6.0.zip`
- `Dataset_S11_Recheck7_Increment_v1.7.0.zip`
- `README_Revision8.md`
- `Revision8_audit.json`
- `DATA_DICTIONARY.txt`
- `Dataset_index.csv`
- `README_EN.txt`
- `Validation_report.csv`

The four standalone documentation files are historical S1–S7 records. Refer to the documentation inside later archives for their respective datasets. The v1.5.0 `Dataset_S10_Revision6_v1.5.0.zip` remains available through that historical release; S11 consolidates the relevant material in v1.6.0.

## Reproduction

Obtain the required versioned data archive and extract the relevant datasets. Configure local inputs and output paths before running scripts. Preserve archived outputs and use a separate working directory for new runs. SCAPS-1D must be obtained separately from its provider.

### Original ML workflow

The recorded original training environment used Python 3.10.12. The historical SciPy version is unknown; the requirements files do not specify a fully frozen environment.

```sh
python -m pip install -r requirements-training.txt
python analysis/Dataset_S4/code/Run33_Paired_Reconstruction_ML.py --data Supplementary_Datasets_S1-S7/Dataset_S4/training_inputs --output work/Run33 --threads 4
python analysis/Dataset_S7/evidence_ablation/Run41/Run41_Final_Provenance_Ablation.py --data Supplementary_Datasets_S1-S7/Dataset_S7/evidence_ablation/Run41/data --output work/Run41_preflight --preflight
```

Run34 and Run38 depend on Run33 fold models; Run35 also needs the eight historical candidate-pool parts and additional inputs. Consult the argument definitions and archived metadata before execution.

### Original plotting workflow

```sh
python -m pip install -r requirements-figures.txt
python figures/Fig12/plot_Fig12_Aligned.py
python figures/Fig14/plot_Fig14_Aligned.py --panel all --dpi 1200
```

The family-coloured S1 figure cannot be recovered without the original row-linked OOF predictions. The single-colour version remains archived. Some historical plot values were reconstructed from visual records instead of original model outputs.

### Seventh-revision analyses

Extract the manual v1.6.0 release asset and Dataset S11. Read the enclosed README, scripts, manifests and audit records. Inspect historical paths and required inputs before execution, particularly for server batch scripts. Verify the downloaded archive using the SHA256 records published with the release. A package integrity check does not by itself demonstrate full workflow reproducibility.

### Eighth-revision analyses

Extract the manual v1.7.0 code asset and the S11 recheck7 incremental archive alongside the required earlier packages. Consult `README_Revision8.md`, `Revision8_audit.json` and the enclosed documentation before execution. Earlier recheck folders, archived simulation curves and the original computational environment remain necessary. Use corrected recheck7 P3 outputs for current reporting and retain historical outputs separately. Check available integrity records before use.

## Historical revision notes

### Revision 2 — v1.1.0

The S8 extension covers uncertainty estimation (Run42), voltage-flag diagnosis (Run43), filtered learning (Run44), recombination sensitivity (Run45), 40-device back-validation (Run46), and paired statistical analysis (Run47). See [README_revision2.md](README_revision2.md). P2 conditions are sensitivity settings, not experimentally calibrated parameters.

### Revision 3 — v1.2.0

The archive `Dataset_S8_Revision3_v1.2.0.zip` adds architecture overlap audits, retrospective P2-H simulations, numerical checks, statistical comparison and plotting. See [Revision3/](Revision3/). All 40 P2-H devices passed the additional numerical residual checks; the primary analysis uses 38 devices, with two retained for exploratory/historical comparisons.

### Revision 4 — v1.3.0

Dataset S9 contains the setting-matched random-control analysis and numerical benchmark. Run54 handles selection; Run55–Run57 cover reconstruction and acceptance; Run58 covers uncertainty and plotting; Run59 documents literature inputs; Run60/EXP10 and Run61 cover benchmarking and diagnostics. Table S47 reproduction is under `Revision4/recheck/`.

The historical random-control selection used seed 42, acceptor concentration 1e19 cm^-3, initial defect density 1e14 cm^-3, thickness 900–1200 nm and at most two devices per absorber. Twenty selected controls were compared against 25 historical ML devices. The accepted control counts were 15 (P1) and 14 (P2-H).

| Setting | ML mean PCE (%) | Random mean PCE (%) | Difference (percentage points) | 95% device-bootstrap CI |
| --- | ---: | ---: | ---: | --- |
| P1 | 29.06 | 13.02 | 16.04 | [11.07, 20.78] |
| P2-H | 20.99 | 9.06 | 11.93 | [7.19, 16.54] |

Bootstrap analyses used 10,000 replicates. The comparison is matched by specified initial settings, not by identical absorbers or devices, and is not proof of causal or experimental superiority. The initial Hossain numerical reconstruction (P0 31.7542%, P1 30.6230%, P2-H 21.2226%; published 24.73%) was subsequently corrected in revision 5.

```sh
python -m pip install -r Revision4/requirements.txt
python Revision4/recheck/recheck_backvalidation.py
```

The Table S47 script uses `devices38.csv`, `P1_matched_1405.csv` and archived reference `output.txt`; it is distinct from the random-control comparison. Run57 requires the seven raw simulation archives, `Revision4_Integrated_Inputs.zip` and `Run55_P0_Source_Index.csv`; Run58 uses `Revision4_Run58_59_Inputs.zip`; Run61 uses EXP10 and SQ reference inputs. Historical paths can require `SCAPS_PROJECT_HOME` and `SCAPS_REVISION4_ROOT`. See [Revision4/README.md](Revision4/README.md).

### Revision 5 — v1.4.0

Dataset S10 introduces the database Top20 P2-H control and corrected benchmarks. Twenty database-ranked configurations were reconstructed with absorber defect-density floor 1e16 cm^-3 and interface capture cross-section floors 1e-15 cm^2. The mean PCEs were 23.387715% (database) and 20.993420% (ML25), with ML-minus-database difference -2.394295 percentage points (95% bootstrap CI [-5.485771, 0.460390], 10,000 resamples, seed 42). This did not establish a statistically significant ML advantage.

Ye et al. experimental-reference comparison ([DOI](https://doi.org/10.1021/acsenergylett.1c00342)), historical 300 nm reconstruction:

| Setting | Voc (V) | Jsc (mA/cm²) | FF (%) | PCE (%) |
| --- | ---: | ---: | ---: | ---: |
| Published experimental reference | 0.64 | 21.81 | 72.1 | 10.10 |
| P0 | 0.944801 | 23.841027 | 74.9137 | 16.8743 |
| P1 | 0.943974 | 23.826661 | 74.9015 | 16.8467 |
| P2-H | 0.809332 | 22.829500 | 73.9948 | 13.6718 |

The reconstruction uses ICBA, an effective ITO contact boundary and literature-informed layer thicknesses, without target-efficiency fitting. It is not an exact replication.

Corrected Hossain et al. numerical benchmark ([DOI](https://doi.org/10.1039/D3RA02910G)): published 24.73%, corrected P0 29.8183%, corrected P1 29.2145%, retained P2-H 21.2226%. The P2-H floors override the corrected interface capture values; final-device resistance settings remain unresolved. This comparison is numerical, not experimental validation. See [Revision5/README.md](Revision5/README.md).

### Revision 6 — v1.5.0

The historical `Dataset_S10_Revision6_v1.5.0.zip` adds recheck3, Figure 11 and Table S55 records, Ye 500 nm P0/P1/P2-H simulations, a 300 nm cross-version check, and Prabhu (2026) baseline reruns. The Prabhu rerun yielded 18.97% versus the reported 13.75%. The new Ye/Prabhu simulations used SCAPS-1D 3.3.10; earlier simulations used 3.3.07. Contact-source corrections did not alter parameter values. See [Revision6/README.md](Revision6/README.md). These records were part of S10 in v1.5.0, before the S11 consolidation.

## Reproducibility limitations

The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw outputs, prediction records and recovery scripts are unavailable or not distributed. Full end-to-end reproduction of every historical calculation is not guaranteed. The original `FILE_MANIFEST.tsv` describes a historical inventory, not every current file. See [release_notes/RELEASE_CHECKLIST.md](release_notes/RELEASE_CHECKLIST.md) for the original checks, and use the version-specific SHA256 records for later packages.

The prescribed recombination and doping constraints are computational sensitivity assumptions rather than material-specific experimental parameterizations. All new performance results are simulated; experimental reference values from the literature are identified separately. Experimental validation remains necessary.

## Data and code availability

- Data: [Zenodo 1.7.0, DOI 10.5281/zenodo.25756474](https://doi.org/10.5281/zenodo.25756474), Datasets S1–S11.
- Code: [GitHub Release v1.7.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.7.0), including the manually uploaded eighth-revision incremental ZIP. Earlier release assets remain necessary for historical workflows.

### Previous releases

| Version | Data | Code |
| --- | --- | --- |
| 1.0.0 | [Zenodo](https://doi.org/10.5281/zenodo.25148012) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.0.0) |
| 1.1.0 | [Zenodo](https://doi.org/10.5281/zenodo.25486464) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.1.0) |
| 1.2.0 | [Zenodo](https://doi.org/10.5281/zenodo.25563119) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.2.0) |
| 1.3.0 | [Zenodo](https://doi.org/10.5281/zenodo.25628097) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.3.0) |
| 1.4.0 | [Zenodo](https://doi.org/10.5281/zenodo.25656687) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.4.0) |
| 1.5.0 | [Zenodo](https://doi.org/10.5281/zenodo.25677932) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.5.0) |
| 1.6.0 | [Zenodo](https://doi.org/10.5281/zenodo.25717132) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.6.0) |

## License and citation

Original authorized research code is licensed under [MIT](LICENSE); the Zenodo data use CC BY 4.0 subject to third-party rights. External software and literature-derived content retain their applicable licenses. Third-party publication PDFs, SCAPS installers and trained model binaries are not intentionally redistributed. Obtain SCAPS-1D separately from Ghent University.

When using the materials, cite the version-specific Zenodo DOI **10.5281/zenodo.25756474**, the corresponding GitHub release and the manuscript when bibliographic information becomes available. See [CITATION.cff](CITATION.cff) for citation metadata and [CHANGELOG.md](CHANGELOG.md) for the release summary.

## Historical file manifest

The root-level `FILE_MANIFEST.tsv` documents the
initial repository archive and its original file
checksums. It is retained for historical traceability
and does not represent a complete inventory or
checksum verification of the current repository.

Subsequent revisions are documented through their
versioned release assets, release notes and associated
verification records. For version 1.7.0, see
`README_Revision8.md` and `Revision8_audit.json`
in the corresponding release assets.
