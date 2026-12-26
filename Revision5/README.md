# Revision 5: Database controls and external benchmarking

Version: 1.4.0

This directory supplements the previously released
SCAPS-ML-Perovskite-Screening repository and supports
leakage-aware and physics-checked screening of perovskite
and antiperovskite solar cells.

## Contents

### Historical analyses

- Run54: Setting-matched random candidate selection.
- Run55: P1 device reconstruction and parameter audits.
- Run56: P2-H device reconstruction.
- Run57: Numerical and physical acceptance checks.
- Run58: Bootstrap comparisons and Figure 11.
- Run59: Literature and material-parameter evidence.
- Run60/EXP10: External CsSnI3 numerical benchmark.
- Run61: Benchmark analysis and figures.
- recheck: Table S47 analysis and input data.

### Revision 5 additions

- recheck2: Database-ranking controls and associated
  input data and analysis scripts.
- Run63-65: Database Top20 P2-H reconstruction,
  numerical acceptance checks and bootstrap comparisons.
- Run67: Literature-informed reconstruction of the
  experimental CsSnI3 device reported by Ye et al. (2021).
- Run68: Corrected Hossain et al. (2023) numerical
  benchmark using literature-reported interface capture
  cross-sections.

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

## Database Top20 control

Twenty database configurations were selected using
their original PCE ranking and reconstructed under P2-H.

The absorber defect-density floor was 1e16 cm^-3.
The electron and hole capture cross-section floors at
both absorber interfaces were 1e-15 cm^2.

Values above the specified floors and all other
simulation parameters were retained.

All 20 configurations passed the acceptance checks.

- Database Top20 mean PCE: 23.387715%.
- ML25 mean PCE: 20.993420%.
- ML25 minus Database Top20: -2.394295 percentage points.
- 95% bootstrap CI: [-5.485771, 0.460390].
- Bootstrap resamples: 10000.
- Random seed: 42.

The comparison does not establish a statistically
significant advantage of ML selection over direct
database ranking.

## External benchmarks

### Ye et al. (2021)

DOI: 10.1021/acsenergylett.1c00342

The experimental device provides a reference for
comparison with the P0, P1 and P2-H simulations.

Experimental PCE: 10.10%.

Simulated PCE:

- P0: 16.8743%.
- P1: 16.8467%.
- P2-H: 13.6718%.

The reconstruction retains ICBA and uses an equivalent
ITO contact boundary. Layer thicknesses are adopted
from supplementary literature rather than verified
experimental thicknesses of the Ye device.

The reconstruction is not an exact experimental
replication. No target-efficiency fitting was performed.

### Hossain et al. (2023)

DOI: 10.1039/D3RA02910G

The P0 and P1 interface capture cross-sections were
corrected according to the reported literature values.

Simulated PCE:

- P0: 29.8183%.
- P1: 29.2145%.
- P2-H: 21.2226%.

The previous P2-H result was retained because the
capture cross-section floors supersede the corrected
literature values.

The final-device resistance settings were not
unambiguously established from the source.

This comparison remains a numerical benchmark,
not experimental validation.

## Data availability

Dataset S10 contains the Revision 5 simulation inputs,
raw simulation outputs, statistical results, parameter
evidence and analysis scripts.

Datasets S1-S9 remain available from previous releases.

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

The Ye reconstruction uses literature-informed
parameters and is not an exact experimental replication.

Full independent end-to-end reproduction has not
been established.
