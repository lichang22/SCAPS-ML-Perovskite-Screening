# Revision 4: Additional validation and benchmarking

Version: 1.3.0

This directory supplements the previously released
SCAPS-ML-Perovskite-Screening repository.

## Contents

- Run54: Setting-matched random candidate selection.
- Run55: P1 device reconstruction and parameter audits.
- Run56: P2-H device reconstruction.
- Run57: Numerical and physical acceptance checks.
- Run58: Bootstrap comparisons and Figure 11.
- Run59: Literature and material-parameter evidence.
- Run60/EXP10: External CsSnI3 numerical benchmark.
- Run61: Benchmark analysis and Figure 12.
- recheck: Table S47 analysis and input data.

## Software

- SCAPS-1D 3.3.07
- Python 3
- NumPy
- pandas
- Matplotlib

Install Python dependencies:

    pip install -r requirements.txt

## Reproduction of Table S47

    cd recheck
    python recheck_backvalidation.py

The original input data and reference output are included.
The reproduced output matches the original output after
normalizing line endings.

## Data availability

The associated Dataset S9 contains the additional data,
device definitions, raw simulation outputs, statistical
results and numerical benchmark records.

Datasets S1-S8 remain available from previous releases.

## Historical dependencies

Some scripts require historical datasets and DEF files.
The SCAPS_PROJECT_HOME and SCAPS_REVISION4_ROOT environment
variables configure supported project paths.

Additional input paths may require local configuration.

## Limitations

The random cohort contains 20 devices, of which 15 P1
and 14 P2-H results passed the acceptance checks.

Not all original recovery-scan scripts are available.
The attempt records document the acceptance decisions.

EXP10 is a literature-based numerical benchmark rather
than experimental validation.

Full independent end-to-end reproduction has not
been established.
