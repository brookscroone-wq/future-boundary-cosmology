# When does a smooth primordial cutoff hide a future tensor boundary?

## Numerical supplement • Brooks Croone • version 1.0.0 • December 2026

> **Source snapshot.** Follow the [repository quick start](../README.md#reproduce-the-results) to rebuild the main CAMB tables from source. The guide below describes the full numerical supplement. The precomputed tables and arrays listed in its manifest are absent from this snapshot, so commands such as `verify.py --hash` and `plots.py` that read those files require additional inputs.

These files accompany the manuscript by Brooks Croone. The main experiment compares theoretical Gaussian skies. The sole observational comparison uses the Planck low-multipole temperature and E likelihoods at fixed parameters. The observational comparison contains no B modes.

## Benchmark inputs and additional tests

Start with [BENCHMARKS.md](BENCHMARKS.md). It maps the rounded values in the manuscript to the input files. From this directory the following commands run the additional tests with the archived arrays.

    python primary_benchmarks.py --out test_primary.csv
    python tail_envelope.py --out test_tail.csv
    python tail_class_check.py
    python statcheck/grid_check.py

The first calculation compares the ideal B sky to the unmodified spectrum and to one specified primordial cutoff. The next two scripts evaluate power bounds for uncertain short-wavelength spectra with CAMB and CLASS. The final command removes the extra grid points and recomputes both curves in Fig. 4(b). The checks are also part of verify.py.

## Reproduce the central results

Use a fresh Python 3.12 environment. Run the following commands in this directory. The first three packages in requirements.txt suffice for the stored-table checks and plots. CAMB and Cobaya are used in the extended calculations. The independent interval calculation uses python-flint.

    python -m pip install -r requirements.txt
    python verify.py --hash
    python plots.py plots

The first verification checks SHA-256 digests before rerunning the calculations. It evaluates the two scalar floors, the fixed decision rule on four projections, the reionization tests and the background and matching diagnostics. It compares the new results with the archived tables. Run without --hash if you have deliberately changed those tables. Do not run with Python assertions disabled.

    python verify.py --mc
    python verify.py --planck

The optional flags can be combined. The first adds four million draws for each of the two validation laws. The second retrieves the public Planck native archives from Cobaya, verifies their digests and evaluates the stored spectra. To run offline, put the two original ZIP files specified in core/planck_test.py under work/planck. The observed data are distributed separately by their provider. The verification script uses temporary output folders. For full regeneration, work on a separate copy and follow the component guides.

## Guide to the manuscript

| Manuscript | Start here | What is reproduced |
| --- | --- | --- |
| II and III | phase, pump | Mode branches, initial conditions, the canonical clock, the tensor speed, and the return to unit speed |
| IV and Appendix D | inputs/future-boundary-tests/experiments/primary, stat_review | Coupling intervals, Gaussian comparison, and an independent interval calculation beginning with padded variance ratios |
| V and VI, Table I | statcheck | Pair power, the monotone decision rule, band restriction, calibration in each cutoff interval and simulations |
| VI, Figs. 1 and 3 | core, boltzmann, priority | CAMB and CLASS projections, rectangle comparisons and alternative primordial shapes |
| VII, Table II | tauchallenge, core/amplitude.py | Separate experiments with six ionization histories or with amplitude and Gaussian lensing |
| VII, data check | core/planck_test.py | Low-temperature and low-E likelihood differences at a second benchmark |
| Appendixes B and C | pump/UNIFORM.md, scalarcheck | Tensor return bound and second Gaussian state construction |
| All four figures | plots.py | Vector PDF figures from the saved data |

The labels shared and refined on the core arrays distinguish CAMB grid resolutions. The code uses c, qc and knee for the dimensionless turnover b. Some baseline scripts use eta for the scalar share h. Check the headers before converting probabilities to percentages. The paper uses percentages for power and false-alarm probability. The ceiling is a bound on the power of all tests with the stated calibration. A power achieved by one rule is a lower bound on optimal power.

The two main target parameters are alpha = 100000 and r = 0.01. Values near alpha = 17011.223 belong to the separate low-multipole comparison. The early rectangle scripts record a wider threshold bracket. The monotone tests in statcheck supersede those thresholds. Additional trial scales or rules in the tables are sensitivity checks. These rules cannot be combined after looking at a sky without recalibration.

## Regenerating the inputs

The stored covariance arrays and projected moments make the short checks independent of fresh Boltzmann integrations. To regenerate them, first follow core/README.md, then boltzmann/README.md and statcheck/README.md. The CLASS exporter requires a separate installation of the CLASS 3.4.5 source tree, a C++ compiler and make. Regenerate the inflationary example with the two settings in pump/README.md. Use the scalarcheck guide with CORE=../core and GRID=../work/angular_all.npz from the scalarcheck directory. In stat_review use BASE=../inputs/future-boundary-tests and the corresponding regenerated tensor grid. Some optional scripts write into their working directory. Keep the original archive intact for checking.

The CAMB and CLASS calculations share the same terminal response. Their agreement tests the projection. The probability checks are conditional on these transfer functions and model assumptions. No interval enclosure of the full Boltzmann solver is claimed.

## Provenance

The new calculations use the software and generated-results licenses in LICENSE. The archived subset in inputs/future-boundary-tests contains code and grids from the author's earlier project with its citation and licensing notices. Ancillary earlier analyses in its guides provide context for the input arrays. The new tests are separate from the earlier public release. arxiv-records.bib is a metadata aid for the subset of literature with arXiv records. The typeset references in the manuscript source are authoritative. No Planck data, compiled codes from CAMB or CLASS, or third-party journal PDFs are bundled.
