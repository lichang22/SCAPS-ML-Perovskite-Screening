
# SCAPS-ML-Perovskite-Screening

Code companion to *Leakage-aware and physics-checked machine-learning screening of A3BX3-, A3BX- and ABX3-based solar cells from SCAPS-1D simulations*.

Research code version v1.5.0. Supporting datasets version 1.5.0 (Datasets S1–S10).

- **Zenodo dataset:** [10.5281/zenodo.25677932](https://doi.org/10.5281/zenodo.25677932)
- **Code license:** MIT License
- **Data license:** CC BY 4.0

## Scope

This archive supports a computational study of 10,011 SCAPS-1D configurations spanning 75 absorber materials and three material families. It includes the 152-profile literature numerical-evidence audit, 1,442 matched physical reconstruction configurations, available matched-label machine-learning predictions and interpretation results, candidate-screening summaries and ranked selections, unified-condition SCAPS-1D back-validation, parameter sensitivity and literature-evidence-filtered ablation.

Seventy-six profiles have complete five-descriptor numerical agreement in the accumulated literature audit; this is not confirmation of historical provenance or experimental validity. The final evidence ablation contains 150,108 PCE out-of-fold prediction records across methods and repeats.

The revision 2 update additionally includes bootstrap uncertainty analysis, physical diagnostics of 37 persistent voltage-flagged configurations, filtered matched-label learning using 1,405 configurations, three-level non-radiative recombination sensitivity analysis, P2 back-validation of 40 devices, and paired P1–P2 statistical comparisons.

The revision 3 update extends the validation workflow through device-architecture audits, retrospective P2-H simulations, numerical consistency checks, device-level statistical comparisons and additional screening-strategy analyses.

The revision 4 update introduces a setting-matched random-control cohort of 20 devices, comparisons with 25 unique historical machine-learning-selected devices, device-level and absorber-level bootstrap uncertainty estimates, missing-result sensitivity analyses, and an external literature-based CsSnI3 numerical benchmark under P0, P1 and P2-H settings.

The revision 5 update adds a database Top20 P2-H control, a literature-informed comparison with the experimental CsSnI3 device of Ye et al. (2021), and a corrected Hossain et al. (2023) numerical benchmark.

The revision 6 update extends Dataset S10 with the recheck3 scripts and data for Figure 11 and Table S55, the Ye device simulations with a 500 nm absorber, the Prabhu (2026) baseline rerun and a corrected parameter-source table.

The original 1,442 matched configurations are retained for historical traceability. The reduced dataset of 1,405 configurations is used to reassess matched-label learning performance after voltage-flag exclusion. The original candidate-screening models are retained for the screening and back-validation comparisons.

The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw simulation/prediction files are not included. All device performance values generated in this study are computational simulation results rather than experimental measurements. Dataset S10 additionally includes explicitly identified experimental reference values from the cited literature.

## Repository layout

The original numbered directories (`01_database` through `07_figures`) are retained as historical working archives. Their original filenames and scripts are kept for traceability. Earlier provisional reconstruction records, including the 1,176-pair working stage, are not the final 1,442-pair dataset.

Use the `analysis/` and `figures/` directories for the original final analysis code where available, the Run42–Run47 directories for revision 2 analyses, and the `Revision3/`, `Revision4/`, `Revision5/` and `Revision6/` directories for subsequent analyses. Do not mix legacy, original matched and filtered matched training labels.

| Directory or file | Description |
| --- | --- |
| `01_database/`–`07_figures/` | Historical working archives retained for traceability |
| [`data_index/`](data_index/) | Original dataset index and documentation for Datasets S1–S7 |
| [`release_notes/`](release_notes/) | Release checks and a suggested Git ignore configuration |
| [`analysis/`](analysis/) | Archived research scripts under their Dataset S1–S7 paths |
| [`figures/`](figures/) | Selected plotting scripts and required small plotting inputs |
| [`Run42/`](Run42/)–[`Run47/`](Run47/) | Additional revision 2 validation and robustness analyses |
| [`Figure10/`](Figure10/) | Visualization of paired P1–P2 back-validation results |
| [`README_revision2.md`](README_revision2.md) | Additional revision 2 workflow documentation |
| [`Revision3/`](Revision3/) | Architecture audits, P2-H sensitivity analysis and statistical comparisons |
| [`Revision4/`](Revision4/) | Setting-matched random-control validation and external numerical benchmarking |
| [`Revision4/recheck/`](Revision4/recheck/) | Table S47 analysis scripts, input data and reference output |
| [`Revision5/`](Revision5/) | Database Top20 control and external benchmark updates |
| [`Revision5/recheck2/`](Revision5/recheck2/) | Database-ranking inputs and analysis scripts |
| [`Revision6/`](Revision6/) | Dataset S10 extension and corrected parameter-source documentation |
| [`Revision6/recheck3/`](Revision6/recheck3/) | Figure 11 and Table S55 data, Ye 500 nm simulations and Prabhu baseline rerun |
| [`requirements-training.txt`](requirements-training.txt) | Recorded major training dependencies |
| [`requirements-figures.txt`](requirements-figures.txt) | Plotting dependencies |
| [`CITATION.cff`](CITATION.cff) | Software citation metadata |
| [`LICENSE`](LICENSE) | MIT License for the authorized original research code |

The original `data_index/Dataset_index.csv` describes Datasets S1–S7. Datasets S8–S10 have separate documentation and file-integrity information within their corresponding ZIP archives.

Internal Run identifiers are retained for traceability.

The historical figure directories retain their original filenames. Fig12 and Fig14 in the original figure archive use the aligned versions. `Fig14_and_S17` is retained primarily for the SI heatmap; use the aligned Fig14 folder for the corresponding original main-text figure. Historical figure filenames do not necessarily correspond to the figure numbering in the latest manuscript revision.

The suggested Git ignore configuration should be merged into an existing `.gitignore` only after review.

The recorded original training environment uses Python 3.10.12. SciPy is not pinned because its historical version is unconfirmed. The plotting requirements do not constitute a frozen environment.

## Supporting datasets

The versioned data archive is maintained on Zenodo.

**Version 1.5.0:** https://doi.org/10.5281/zenodo.25677932

| Dataset | Description |
| --- | --- |
| S1 | Original SCAPS-1D database containing 10,011 simulated device configurations |
| S2 | Literature numerical-evidence audit of 152 material parameter profiles |
| S3 | Matched physical reconstruction of 1,442 device configurations |
| S4 | Matched-label machine-learning results, grouped validation and model interpretation |
| S5 | Physics-checked candidate-screening summaries and ranked selections |
| S6 | Unified-condition SCAPS-1D back-validation and numerical verification |
| S7 | Controlled parameter sensitivity and literature-evidence-filtered ablation |
| S8 | Additional validation and robustness analyses conducted during revisions 2 and 3 |
| S9 | Setting-matched random-control validation, external numerical benchmarking and Table S47 reproduction records |
| S10 | Database Top20 P2-H control, Ye experimental-reference comparison, corrected Hossain numerical benchmark, and revision 6 extension with Figure 11 and Table S55 records, Ye 500 nm simulations, Prabhu baseline rerun and corrected parameter-source documentation |

The version 1.5.0 Zenodo archive contains the following files:

- `Supplementary_Datasets_S1-S7.zip`
- `Dataset_S8_Additional_Validation_and_Robustness.zip`
- `Dataset_S8_Revision3_v1.2.0.zip`
- `Dataset_S9_Revision4_v1.3.0.zip`
- `Dataset_S10_Revision5_v1.4.0.zip`
- `Dataset_S10_Revision6_v1.5.0.zip`
- `DATA_DICTIONARY.txt`
- `Dataset_index.csv`
- `README_EN.txt`
- `Validation_report.csv`

The original standalone data dictionary, dataset index, README and validation report describe Datasets S1–S7. Documentation and file-integrity information for subsequent supplementary analyses are provided within their corresponding ZIP archives.

The original datasets and previously released supplementary archives are retained without replacement.

### Previous dataset versions

| Version | DOI |
| --- | --- |
| 1.0.0 | https://doi.org/10.5281/zenodo.25148012 |
| 1.1.0 | https://doi.org/10.5281/zenodo.25486464 |
| 1.2.0 | https://doi.org/10.5281/zenodo.25563119 |
| 1.3.0 | https://doi.org/10.5281/zenodo.25628097 |
| 1.4.0 | https://doi.org/10.5281/zenodo.25656687 |

## Reproduction

Download the required supplementary archives from the corresponding versioned Zenodo data record and extract them into appropriate local directories.

Run scripts from the repository root or the documented working directory with explicit paths to the extracted datasets. Use new output directories rather than overwriting the archived results.

### Original machine-learning workflow

```sh
python -m pip install -r requirements-training.txt

python analysis/Dataset_S4/code/Run33_Paired_Reconstruction_ML.py --data Supplementary_Datasets_S1-S7/Dataset_S4/training_inputs --output work/Run33 --threads 4

python analysis/Dataset_S7/evidence_ablation/Run41/Run41_Final_Provenance_Ablation.py --data Supplementary_Datasets_S1-S7/Dataset_S7/evidence_ablation/Run41/data --output work/Run41_preflight --preflight
```

Run34 and Run38 require the trained fold models from Run33; Run35 additionally requires the eight original candidate-pool parts and other inputs. Inspect `--help` and the archived metadata before running.

SCAPS-1D is separate third-party software and must be obtained from its provider. Some archived scripts retain historical paths and may require explicit path configuration.

### Original figure reproduction

```sh
python -m pip install -r requirements-figures.txt

python figures/Fig12/plot_Fig12_Aligned.py

python figures/Fig14/plot_Fig14_Aligned.py --panel all --dpi 1200
```

Fig. S1 family colouring requires the unavailable original row-linked OOF predictions; the archived single-colour plot is retained. Some legacy figure coordinates/importance values were recovered from archived visualizations, not original numerical model outputs.

Not all historical plots or experiments can be regenerated with this repository alone.

## Revision 2: Additional validation and robustness

The revision 2 update extends the original v1.0.0 workflow with additional physical diagnostics, statistical uncertainty analysis, filtered matched-label learning, and non-radiative recombination sensitivity analysis.

| Directory | Description |
| --- | --- |
| [Run42](Run42/) | Bootstrap confidence intervals and paired model-error comparisons |
| [Run43](Run43/) | Physical diagnostics of 37 persistent voltage-flagged configurations |
| [Run44](Run44/) | Matched-label learning after voltage-flag exclusion (1,405 configurations) |
| [Run45](Run45/) | Three-level non-radiative recombination sensitivity analysis |
| [Run46](Run46/) | P2 SCAPS-1D back-validation of 40 devices |
| [Run47](Run47/) | Paired P1–P2 statistical comparisons and screening robustness analysis |
| [Figure10](Figure10/) | Visualization of P1–P2 back-validation results |

Detailed documentation of the additional analysis workflow is provided in [README_revision2.md](README_revision2.md).

The corresponding supplementary records are organized in Dataset S8, including simulation definitions, available raw outputs, machine-learning results, statistical comparisons, and file-integrity information.

The original v1.0.0 workflow and Datasets S1–S7 are retained for reproducibility. The revision 2 update adds Run42–Run47, Figure 10 visualization code and Dataset S8.

The P2 non-radiative constraints are exploratory sensitivity settings rather than experimentally calibrated loss parameters. The additional simulations assess numerical robustness and do not establish the practical attainability of the predicted device efficiencies.

## Revision 3: Architecture audit and P2-H sensitivity analysis

The revision 3 update extends Dataset S8 with additional architecture audits, retrospective physical reconstruction, P2-H sensitivity analysis, numerical consistency checks, and statistical comparisons of screening strategies.

The supplementary archive is:

`Dataset_S8_Revision3_v1.2.0.zip`

The associated analysis code is retained in [Revision3/](Revision3/).

The revision 3 analyses include:

- Architecture-overlap and exclusion audits.
- Additional SCAPS-1D simulations under P2-H settings.
- Numerical and physical consistency checks.
- Device-level and screening-strategy statistical comparisons.
- Bootstrap uncertainty estimates and surrogate-model performance analyses.
- Additional plotting and documentation records.

The P2-L and P2-H settings represent prescribed sensitivity-testing conditions rather than material-specific experimentally calibrated parameterizations.

The original revision 2 archive is retained alongside the revision 3 extension.

## Revision 4: Setting-matched random-control validation and numerical benchmarking

The revision 4 update adds Run54–Run61 and Dataset S9 to examine screening performance under matched absorber settings and to investigate sensitivity to different physical assumptions through an external numerical benchmark.

### Analysis directories

| Directory | Description |
| --- | --- |
| [Run54](Revision4/Run54/) | Setting-matched random candidate selection |
| [Run55](Revision4/Run55/) | P1 device reconstruction and donor-profile audits |
| [Run56](Revision4/Run56/) | P2-H device reconstruction and parameter audits |
| [Run57](Revision4/Run57/) | Numerical and physical acceptance checks |
| [Run58](Revision4/Run58/) | Bootstrap comparisons, sensitivity analyses and Figure 11 |
| [Run59](Revision4/Run59/) | Literature and material-parameter evidence |
| [Run60/EXP10](Revision4/Run60/EXP10/) | External CsSnI3 numerical benchmark |
| [Run61](Revision4/Run61/) | Benchmark performance, recombination analysis and Figure 12 |
| [recheck](Revision4/recheck/) | Reproduction of Table S47 statistics |

Detailed documentation is provided in [Revision4/README.md](Revision4/README.md).

### Setting-matched random control

Twenty candidates were selected from the eligible screening pool without prediction-based ranking or filtering, using random seed 42.

The selection was restricted to matched-support candidates satisfying the following absorber settings:

- Acceptor concentration: 1e19 cm^-3.
- Initial defect density: 1e14 cm^-3.
- Absorber thickness: 900–1200 nm.
- Maximum selected devices per absorber: two.

The selected random-control cohort was compared with 25 unique historical machine-learning-selected devices satisfying the corresponding initial setting constraints.

Fifteen P1 and fourteen P2-H random-control results passed the numerical and physical acceptance checks. Unaccepted devices are retained in the audit records and excluded from the primary accepted-result summaries.

| Setting | Historical ML devices | Accepted random devices | ML mean PCE (%) | Random mean PCE (%) | Mean difference (percentage points) | 95% device-bootstrap CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| P1 | 25 | 15/20 | 29.06 | 13.02 | 16.04 | [11.07, 20.78] |
| P2-H | 25 | 14/20 | 20.99 | 9.06 | 11.93 | [7.19, 16.54] |

The primary bootstrap analysis uses 10,000 replicates. Absorber-level bootstrap comparisons and missing-result sensitivity analyses are also included.

The cohorts are matched by specified initial absorber settings rather than by individual device or absorber identity. Differences in absorber composition, historical selection and numerical acceptance remain. These comparisons do not establish a causal advantage or experimental superiority.

### External numerical benchmark (historical revision 4 results)

The P0 and P1 values below are superseded by the corrected revision 5 benchmark; they are retained for historical traceability.

An external CsSnI3-based numerical device was reconstructed using literature-reported parameters and evaluated under P0, P1 and P2-H settings.

Reference: Hossain et al., *RSC Advances*, 2023, 13, 23514–23537.

DOI: https://doi.org/10.1039/D3RA02910G

| Setting | PCE (%) |
| --- | ---: |
| Published numerical reference | 24.73 |
| P0 reconstruction | 31.7542 |
| P1 reconstruction | 30.6230 |
| P2-H reconstruction | 21.2226 |

The supplementary archive includes the device definitions, parameter audits, available raw simulation outputs, numerical consistency checks, photovoltaic parameter comparisons, recombination analysis and associated figures.

The benchmark is a literature-based numerical reconstruction, not experimental validation. Differences in incompletely reported parameters and physical assumptions remain relevant to the comparison.

### Reproduction of Table S47

The `Revision4/recheck/` directory contains:

- `recheck_backvalidation.py`
- `devices38.csv`
- `P1_matched_1405.csv`
- `output.txt`

Run the analysis using:

```sh
python -m pip install -r Revision4/requirements.txt

python Revision4/recheck/recheck_backvalidation.py
```

The reproduced output was verified against the archived reference output after normalization of line endings.

This historical analysis is distinct from the newly added setting-matched random-control comparison. The two analyses should not be combined or interpreted as using the same control cohort.

### Revision 4 statistical analysis and figures

The Run57 analysis requires the seven archived raw SCAPS ZIP files, `Revision4_Integrated_Inputs.zip`, and `Run55_P0_Source_Index.csv` in a common input directory.

The Run58 plotting script accepts the archived `Revision4_Run58_59_Inputs.zip` as its input.

The Run61 analysis uses the archived EXP10 simulation outputs and the corresponding SQ reference information.

Inspect the scripts, argument definitions and accompanying archive documentation before execution.

Some reconstruction and candidate-selection scripts depend on historical datasets and source DEF files. The `SCAPS_PROJECT_HOME` and `SCAPS_REVISION4_ROOT` environment variables configure supported project paths. Additional local path configuration may be required.

Not all original recovery-scan scripts are available. Available raw outputs, attempt records and acceptance audits are retained to document the numerical workflow.

## Revision 5: Database controls and external benchmarking

The revision 5 update adds [Revision5/](Revision5/) and `Dataset_S10_Revision5_v1.4.0.zip`. The data archive includes the original `recheck2` files, simulation definitions, raw SCAPS-1D outputs, statistical results, parameter evidence, analysis scripts and audit records from the three final result archives.

### Database Top20 P2-H control

Twenty configurations ranked by original database PCE were reconstructed under P2-H using their corresponding P1 definitions. The absorber defect-density floor was 1e16 cm^-3, and the electron and hole capture cross-section floors at both absorber interfaces were 1e-15 cm^2. Values above the floors and other parameters were retained.

| Cohort | Accepted devices | Mean PCE (%) |
| --- | ---: | ---: |
| Database Top20 | 20/20 | 23.387715 |
| ML25 | 25/25 | 20.993420 |

The mean difference (ML minus database) was -2.394295 percentage points, with a 95% device-bootstrap CI of [-5.485771, 0.460390] (10,000 resamples, seed 42). This comparison does not establish a statistically significant advantage of ML selection over direct database ranking. The cohorts are not strictly matched in absorber identity and thickness.

### Ye et al. experimental-reference comparison (300 nm, revision 5)

Reference: https://doi.org/10.1021/acsenergylett.1c00342

| Setting | Voc (V) | Jsc (mA/cm^2) | FF (%) | PCE (%) |
| --- | ---: | ---: | ---: | ---: |
| Published experimental reference | 0.64 | 21.81 | 72.1 | 10.10 |
| P0 | 0.944801 | 23.841027 | 74.9137 | 16.8743 |
| P1 | 0.943974 | 23.826661 | 74.9015 | 16.8467 |
| P2-H | 0.809332 | 22.829500 | 73.9948 | 13.6718 |

The reconstruction retains ICBA, uses an equivalent ITO contact boundary and adopts layer thicknesses from supplementary literature rather than verified experimental thicknesses of the Ye device. No target-efficiency fitting was performed. This is a literature-informed comparison, not an exact experimental replication.

### Corrected Hossain et al. numerical benchmark

Reference: https://doi.org/10.1039/D3RA02910G

| Setting | PCE (%) |
| --- | ---: |
| Published numerical reference | 24.73 |
| Corrected P0 | 29.8183 |
| Corrected P1 | 29.2145 |
| Retained P2-H | 21.2226 |

The P0 and P1 interface capture cross-sections were corrected according to the literature. The P2-H capture cross-section floors supersede the corrected values; the previous P2-H result was retained. Final-device resistance settings were not unambiguously established from the source. This remains a numerical benchmark rather than experimental validation.

See [Revision5/README.md](Revision5/README.md) and Dataset S10 for archive contents and limitations. The original result archives are retained without modification.

## Revision 6: Dataset S10 extension and parameter-source corrections

Version 1.5.0 retains all files from version 1.4.0 and extends Dataset S10 through `Dataset_S10_Revision6_v1.5.0.zip`. No Dataset S11 is introduced.

The [Revision6/](Revision6/) directory contains the original `recheck3` files, the corrected `Parameter_Evidence.csv`, English documentation and SHA-256 checksums.

- Scripts and data supporting Figure 11 and the P2-H comparison in Table S55.
- Simulations of the CsSnI3 cell of Ye et al. with a 500 nm absorber under P0, P1 and P2-H, together with a 300 nm P0 cross-version check.
- A rerun of the Prabhu (2026) source simulation using its published inputs and associated sensitivity checks. The rerun did not reproduce the published baseline (simulated PCE 18.97%, reported 13.75%).
- Corrected Ag and ITO work-function source documentation. The Ag value of 4.26 eV is retained as a modelling assumption with independent literature support (DOI: 10.1039/D6RA04398D, Section 3.1.3); its original historical source was not established, and Prabhu Fig. 1b gives 4.3 eV. The ITO value of 4.70 eV is attributed to Prabhu (2026), Fig. 1b (DOI: 10.1016/j.rineng.2026.114043). The simulation values are unchanged. The corrected table supersedes the corresponding parameter-source table in the revision 5 archive.

The 500 nm Ye simulations, Prabhu reruns and 300 nm cross-version check used SCAPS-1D 3.3.10; the earlier simulations used SCAPS-1D 3.3.07. The raw results and device definitions are retained without modification. No new simulation was performed in preparing the release archive.

See [Revision6/README.md](Revision6/README.md) for details. The Prabhu article PDF and the SCAPS-1D program are not included. The existing author list and author order remain unchanged.

## Release checklist and reproducibility limitations

The root-level `FILE_MANIFEST.tsv` is retained as a historical archive manifest and does not represent a complete checksum inventory of the current repository.

Datasets S8–S10 include separate documentation and file-integrity records within their corresponding supplementary archives.

See [release_notes/RELEASE_CHECKLIST.md](release_notes/RELEASE_CHECKLIST.md) for the original release checks, [README_revision2.md](README_revision2.md) for the revision 2 workflow, and [Revision4/README.md](Revision4/README.md) for the additional revision 4 documentation.

The repository retains historical working archives alongside the released analysis code. A syntax check alone is not an end-to-end reproducibility test.

Some historical inputs, trained model binaries, prediction records and recovery-scan scripts are unavailable or are not included in the public archive. Consequently, complete end-to-end reproduction of every historical analysis is not guaranteed.

The additional validation and benchmarking analyses assess computational consistency and sensitivity to prescribed physical assumptions. Experimental validation remains necessary.

## Data and code availability

- **Dataset version:** 1.5.0 (Datasets S1–S10)
- **Zenodo DOI:** [10.5281/zenodo.25677932](https://doi.org/10.5281/zenodo.25677932)
- **Code version:** [v1.5.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.5.0)
- **Code repository:** https://github.com/lichang22/SCAPS-ML-Perovskite-Screening
- **Code license:** MIT License
- **Data license:** CC BY 4.0

### Previous releases

| Version | Dataset | Code |
| --- | --- | --- |
| 1.0.0 | [Zenodo](https://doi.org/10.5281/zenodo.25148012) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.0.0) |
| 1.1.0 | [Zenodo](https://doi.org/10.5281/zenodo.25486464) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.1.0) |
| 1.2.0 | [Zenodo](https://doi.org/10.5281/zenodo.25563119) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.2.0) |
| 1.3.0 | [Zenodo](https://doi.org/10.5281/zenodo.25628097) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.3.0) |
| 1.4.0 | [Zenodo](https://doi.org/10.5281/zenodo.25656687) | [GitHub](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.4.0) |

## License and third-party materials

The original research code for which the copyright holders have granted permission is distributed under the [MIT License](LICENSE).

The supporting datasets archived on Zenodo are distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0), subject to applicable third-party rights.

Third-party materials remain subject to their respective rights and licenses. The MIT License does not supersede the licensing conditions of third-party software, literature-derived materials or external resources.

No third-party paper PDFs, notebook photographs, SCAPS installer or model binaries are intentionally included.

SCAPS-1D is distributed by Ghent University and must be obtained separately.

## Citation and reuse

When using these materials, please cite the versioned Zenodo dataset:

https://doi.org/10.5281/zenodo.25677932

Please also cite the corresponding GitHub code release and the associated manuscript when bibliographic details are available.

Software citation metadata is provided in [CITATION.cff](CITATION.cff).

Reuse is subject to the applicable licenses and third-party rights.

All photovoltaic performance values generated in this study are computational simulation results rather than experimental measurements. Dataset S10 additionally includes explicitly identified experimental reference values from the cited literature.
