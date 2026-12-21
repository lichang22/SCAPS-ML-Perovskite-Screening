
# SCAPS-ML-Perovskite-Screening

Code companion to *Leakage-aware and physics-constrained machine-learning screening of A3BX3-, A3BX- and ABX3-based solar cells from SCAPS-1D simulations*.

Research code version v1.1.0. Supporting datasets version 1.1.0 (Datasets S1–S8). Supporting datasets version 1.1.0 (Datasets S1–S8).

- **Zenodo dataset:** [10.5281/zenodo.25486464](https://doi.org/10.5281/zenodo.25486464)
- **Code license:** MIT License
- **Data license:** CC BY 4.0

## Scope

This archive supports a computational study of 10,011 SCAPS-1D configurations spanning 75 absorber materials and three material families. It includes the 152-profile literature numerical-evidence audit, 1,442 matched physical reconstruction configurations, available matched-label machine-learning predictions and interpretation results, candidate-screening summaries and ranked selections, unified-condition SCAPS-1D back-validation, parameter sensitivity and literature-evidence-filtered ablation.

Seventy-six profiles have complete five-descriptor numerical agreement in the accumulated literature audit; this is not confirmation of historical provenance or experimental validity. The final evidence ablation contains 150,108 PCE out-of-fold prediction records across methods and repeats.

The revision 2 update additionally includes bootstrap uncertainty analysis, physical diagnostics of 37 persistent voltage-flagged configurations, filtered matched-label learning using 1,405 configurations, three-level non-radiative recombination sensitivity analysis, P2 back-validation of 40 devices, and paired P1–P2 statistical comparisons.

The original 1,442 matched configurations are retained for historical traceability. The reduced dataset of 1,405 configurations is used to reassess matched-label learning performance after voltage-flag exclusion. The original candidate-screening models are retained for the screening and back-validation comparisons.

The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw simulation/prediction files are not included. All device performance values are computational simulation results rather than experimental measurements.

## Repository layout

The original numbered directories (`01_database` through `07_figures`) are retained as historical working archives. Their original filenames and scripts are kept for traceability. Earlier provisional reconstruction records (including the 1,176-pair working stage) are not the final 1,442-pair dataset. Use the `analysis/` and `figures/` directories for the original final analysis code where available, and the Run42–Run47 directories for the additional revision 2 analyses. Do not mix legacy, original matched and filtered matched training labels.

| Directory or file | Description |
| --- | --- |
| `01_database/`–`07_figures/` | Historical working archives retained for traceability |
| [`data_index/`](data_index/) | Original dataset index and documentation for Datasets S1–S7 |
| [`release_notes/`](release_notes/) | Release checks and a suggested Git ignore configuration |
| [`analysis/`](analysis/) | Archived research scripts under their Dataset S1–S7 paths |
| [`figures/`](figures/) | Selected plotting scripts and required small plotting inputs |
| [`Run42/`](Run42/)–[`Run47/`](Run47/) | Additional validation and robustness analyses |
| [`Figure10/`](Figure10/) | Visualization of paired P1–P2 back-validation results |
| [`README_revision2.md`](README_revision2.md) | Additional revision 2 workflow documentation |
| [`requirements-training.txt`](requirements-training.txt) | Recorded major training dependencies |
| [`requirements-figures.txt`](requirements-figures.txt) | Plotting dependencies |
| [`LICENSE`](LICENSE) | MIT License for the authorized original research code |

The original `data_index/Dataset_index.csv` describes Datasets S1–S7. Dataset S8 has separate documentation and file-integrity information within its corresponding ZIP archive.

Internal Run identifiers are retained for traceability.

Fig12 and Fig14 use the latest aligned versions. `Fig14_and_S17` is retained primarily for the SI heatmap; use the aligned Fig14 folder for the main text.

The suggested Git ignore configuration should be merged into an existing `.gitignore` only after review.

The recorded training environment uses Python 3.10.12. SciPy is not pinned because its historical version is unconfirmed. The plotting requirements do not constitute a frozen environment.

## Supporting datasets

The versioned data archive is publicly available from Zenodo:

**Version 1.1.0:** https://doi.org/10.5281/zenodo.25486464

| Dataset | Description |
| --- | --- |
| S1 | Original SCAPS-1D database containing 10,011 simulated device configurations |
| S2 | Literature numerical-evidence audit of 152 material parameter profiles |
| S3 | Matched physical reconstruction of 1,442 device configurations |
| S4 | Matched-label machine-learning results, grouped validation and model interpretation |
| S5 | Physics-constrained candidate-screening summaries and ranked selections |
| S6 | Unified-condition SCAPS-1D back-validation and numerical verification |
| S7 | Controlled parameter sensitivity and literature-evidence-filtered ablation |
| S8 | Additional validation and robustness analyses conducted during revision 2 |

The Zenodo archive contains the following files:

- `Supplementary_Datasets_S1-S7.zip`
- `Dataset_S8_Additional_Validation_and_Robustness.zip`
- `DATA_DICTIONARY.txt`
- `Dataset_index.csv`
- `README_EN.txt`
- `Validation_report.csv`

The original standalone data dictionary, dataset index, README and validation report describe Datasets S1–S7. Documentation and file-integrity information for Dataset S8 are provided within the corresponding ZIP archive.

The original dataset version 1.0.0 remains available at https://doi.org/10.5281/zenodo.25148012.

## Reproduction

Extract the separate `Supplementary_Datasets_S1-S7.zip` and `Dataset_S8_Additional_Validation_and_Robustness.zip` from the versioned Zenodo data record.

Run scripts from the repository root with explicit paths to the extracted datasets. Example commands below assume the extracted `Supplementary_Datasets_S1-S7` folder is in that root. Use new output directories, not the archived results.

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

## Release checklist and reproducibility limitations
The root-level `FILE_MANIFEST.tsv` is retained as a historical archive manifest and does not represent a complete checksum inventory of the current repository. Dataset S8 includes its own file-integrity manifest. See [Release v1.1.0 notes](release_notes/RELEASE_v1.1.0.md) for the additional validation workflow and archive scope.

See [release_notes/RELEASE_CHECKLIST.md](release_notes/RELEASE_CHECKLIST.md) for the original release checks and [README_revision2.md](README_revision2.md) for the additional revision 2 workflow.

The repository retains historical working archives alongside the released analysis code. A syntax check alone is not an end-to-end reproducibility test.

Some historical inputs, trained model binaries and prediction records are unavailable or are not included in the public archive. Consequently, complete end-to-end reproduction of every historical experiment is not guaranteed.

## Data and code availability

- **Dataset version:** 1.1.0 (Datasets S1–S8)
- **Zenodo DOI:** [10.5281/zenodo.25486464](https://doi.org/10.5281/zenodo.25486464)
- **Code version:** [v1.1.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.1.0)
- **Code repository:** https://github.com/lichang22/SCAPS-ML-Perovskite-Screening
- **Code license:** MIT License
- **Data license:** CC BY 4.0
- **Previous dataset version:** [v1.0.0](https://doi.org/10.5281/zenodo.25148012)
- **Previous code release:** [v1.0.0](https://github.com/lichang22/SCAPS-ML-Perovskite-Screening/releases/tag/v1.0.0)

## License and third-party materials

The original research code for which the copyright holders have granted permission is distributed under the [MIT License](LICENSE).

The supporting datasets archived on Zenodo are distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0), subject to applicable third-party rights.

Third-party materials remain subject to their respective rights and licenses. The MIT License does not supersede the licensing conditions of third-party software, literature-derived materials or external resources.

No third-party paper PDFs, notebook photographs, SCAPS installer or model binaries are intentionally included.

SCAPS-1D is distributed by the University of Ghent and must be obtained separately.

## Citation and reuse

When using these materials, please cite the versioned Zenodo dataset:

https://doi.org/10.5281/zenodo.25486464

Please also cite the corresponding GitHub code release when available and the associated manuscript when bibliographic details are available.

Reuse is subject to the applicable licenses and third-party rights.

All reported photovoltaic performance values are computational simulation results rather than experimental measurements.
