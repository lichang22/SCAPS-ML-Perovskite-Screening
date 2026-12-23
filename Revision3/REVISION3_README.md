# Revision 3: Additional analysis scripts

Release version: v1.2.0

This directory contains additional analysis and
visualization scripts prepared during the third
revision of the manuscript.

## Run descriptions

- Run48: Architecture overlap audit and retrospective
  reproduction of the six original audit tables.
- Run49: Strong non-radiative constraint (P2-H)
  simulation preparation and integrated processing.
- Run50: Numerical result audit of P2-H simulations.
- Run51: Device-level statistics, rank correlations
  and bootstrap comparisons.
- Run52: Surrogate-model performance evaluation
  under P2-H conditions.
- Run53: Updated Figure 10 visualization.

## Reproduction notes

The corresponding input data, simulation files,
audit results and plotting data are archived in
the supplementary dataset.

The Run48 script was retrospectively reconstructed.
All six reconstructed tables agreed with the
archived original tables within numerical tolerance.

The P2-H setting is a prescribed sensitivity
constraint rather than a material-specific
experimental parameterization.

Absence of direct architecture overlap does not
exclude indirect effects on the original
surrogate-model predictions.

Python dependencies include pandas, numpy,
scipy and matplotlib. Additional requirements
are specified by the individual scripts.

SCAPS-1D is required to reproduce the device
simulations themselves.
