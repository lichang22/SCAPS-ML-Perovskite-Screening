# SCAPS-ML-Perovskite-Screening

Code companion to *Leakage-aware and physics-constrained machine-learning screening of A3BX3-, A3BX- and ABX3-based solar cells from SCAPS-1D simulations*.

**Pre-publication review version.** DOI and repository release URL are pending. No public release or license approval is implied by this preparation package.

## Scope

This archive supports a computational study of 10,011 SCAPS-1D configurations spanning 75 absorber materials and three material families. It includes the 152-profile literature numerical-evidence audit, 1,442 matched physical reconstruction configurations, available matched-label machine-learning predictions and interpretation results, candidate-screening summaries and ranked selections, unified-condition SCAPS-1D back-validation, parameter sensitivity and literature-evidence-filtered ablation. Seventy-six profiles have complete five-descriptor numerical agreement in the accumulated literature audit; this is not confirmation of historical provenance or experimental validity. The final evidence ablation contains 150,108 PCE out-of-fold prediction records across methods and repeats. The complete two-million-candidate prediction pool, 180 trained model binaries and some historical raw simulation/prediction files are not included. All device performance values are computational, not measured.

## Repository layout

The original numbered directories (`01_database` through `07_figures`) are retained as historical working archives. Their original filenames and scripts are kept for traceability. Earlier provisional reconstruction records (including the 1,176-pair working stage) are not the final 1,442-pair dataset. Use the `analysis/` and `figures/` directories below for the final revision code where available. Do not mix legacy and final training labels.

- `data_index/Dataset_index.csv`: scope and index of Datasets S1–S7 in the separate Zenodo archive. The DOI is pending.
- `release_notes/`: release checks and a suggested Git ignore configuration. Merge the latter into an existing `.gitignore` only after review.

- `analysis/`: archived research scripts under their Dataset S1–S7 paths. Internal Run identifiers are retained for traceability.
- `figures/`: selected plotting scripts and required small plotting inputs. Fig12 and Fig14 use the latest aligned versions. `Fig14_and_S17` is retained primarily for the SI heatmap; use the aligned Fig14 folder for main text.
- `requirements-training.txt`: recorded major training versions (Python 3.10.12); SciPy is not pinned because its historical version is unconfirmed.
- `requirements-figures.txt`: plotting dependencies (not a frozen environment).

## Reproduction

Extract the separate `Supplementary_Datasets_S1-S7.zip` from the data record. Run scripts from the repository root with explicit paths to the extracted datasets. Example commands below assume the extracted `Supplementary_Datasets_S1-S7` folder is in that root. Use new output directories, not the archived results.

```sh
python -m pip install -r requirements-training.txt
python analysis/Dataset_S4/code/Run33_Paired_Reconstruction_ML.py --data Supplementary_Datasets_S1-S7/Dataset_S4/training_inputs --output work/Run33 --threads 4
python analysis/Dataset_S7/evidence_ablation/Run41/Run41_Final_Provenance_Ablation.py --data Supplementary_Datasets_S1-S7/Dataset_S7/evidence_ablation/Run41/data --output work/Run41_preflight --preflight
```

Run34 and Run38 require the trained fold models from Run33; Run35 additionally requires the eight original candidate-pool parts and other inputs. Inspect `--help` and the archived metadata before running. SCAPS-1D is separate third-party software; obtain it from its provider. Some archived scripts retain historical paths and may require explicit path configuration.

```sh
python -m pip install -r requirements-figures.txt
python figures/Fig12/plot_Fig12_Aligned.py
python figures/Fig14/plot_Fig14_Aligned.py --panel all --dpi 1200
```

Fig. S1 family colouring requires the unavailable original row-linked OOF predictions; the archived single-colour plot is retained. Some legacy figure coordinates/importance values were recovered from archived visualizations, not original numerical model outputs. Not all historical plots or experiments can be regenerated with this repository alone.

## Release checklist

See `release_notes/RELEASE_CHECKLIST.md`. The current repository is a private review archive. A syntax check alone is not an end-to-end reproducibility test.

## Citation and reuse

Cite the manuscript and versioned Zenodo data record once published. Authors must approve the creator list, rights and license before public release. No third-party paper PDFs, notebook photographs, SCAPS installer or model binaries are intentionally included. Review archived simulation files, nested archives, metadata paths and third-party material rights before publishing.

## Data availability

The supplementary datasets (Datasets S1–S7)
supporting this study are archived in Zenodo.

Reserved DOI: 10.5281/zenodo.25148012

The DOI will become active upon publication
of the Zenodo dataset.
