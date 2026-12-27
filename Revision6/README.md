# Dataset S10 supplement — Revision 6 (v1.5.0)

This archive extends Dataset S10 from version 1.4.0. Datasets S1–S10 and previously released files are retained; no Dataset S11 is introduced.

## Contents

- `recheck3/`: complete author-supplied revision files, including scripts and data for Figure 11 and the P2-H comparison in Table S55.
- `recheck3/scaps_runs/`: source and modified SCAPS device definition files, simulation scripts, raw IV outputs, parameter-change records and summary data for the Ye et al. CsSnI3 device with a 500 nm absorber under P0, P1 and P2-H, the 300 nm P0 cross-version check, and the Prabhu (2026) baseline rerun and sensitivity checks.
- `Parameter_Evidence.csv`: corrected parameter-source table for the previously archived Ye device reconstruction. Only the Ag and ITO work-function source records have been corrected; simulation values are unchanged. This file supersedes the corresponding table in the v1.4.0 archive.
- `SHA256SUMS.txt`: SHA-256 checksums of all files in this supplement except the manifest itself.

## Software and scope

The 500 nm Ye simulations, Prabhu reruns and 300 nm cross-version check used SCAPS-1D 3.3.10. The earlier simulations underlying the other comparisons used SCAPS-1D 3.3.07. SCAPS-1D is not distributed in this archive. No third-party article PDF is included.

The Prabhu rerun did not reproduce the published baseline (simulated PCE 18.97%, reported 13.75%). The raw results and sensitivity variants are retained without alteration. No new simulation was performed in preparing this archive.

Ag work function: 4.26 eV is retained as a modeling assumption with independent literature support from Mujahid et al., RSC Advances 16 (2026), 46040–46073, Section 3.1.3, DOI: 10.1039/D6RA04398D. The original historical source was not established; Prabhu Fig. 1b gives 4.3 eV. ITO work function: 4.70 eV is attributed to Prabhu (2026), Fig. 1b, DOI: 10.1016/j.rineng.2026.114043.
