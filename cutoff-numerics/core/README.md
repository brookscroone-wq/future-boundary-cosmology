# Scalar and tensor experiments

Run commands in this directory with the neighboring directories intact. Python 3.12 was used. See the parent requirements file. If regenerating, work in a copy. The reference cosmology and statistical conventions are in Sections IV–VI of the manuscript. The primary threshold calculation is in ../statcheck. This folder contains baseline, rectangle, and sensitivity tests.

## Saved grids

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=2
    mkdir -p ../work
    python critical_link.py
    python separate.py shared
    python separate.py refined
    python amplitude.py shared
    python amplitude.py refined
    python exit_transfer.py
    (cd ../boltzmann && python partial.py --core ../core)

The names shared and refined refer to angular grid resolutions. They do not change the physical linkage assumption. File columns c, knee and qc all denote the dimensionless turnover b. T, E and B are sky fields. Covariances in the npz grids are raw angular power in microkelvin squared ordered TT, EE, BB, TE. The scalar grid has zero primary B. The joint likelihood retains the TE cross term. The signed quadratic-form inversion uses positive and negative weights. A negative numerical threshold for the second score is the code convention for the upper tail.

* critical_link.py reads shared.npz and refined.npz. It uses the neighboring intersection module to evaluate the 48% upper and 55% lower comparisons, then simulates 500,000 skies in each grid with a fixed random seed. The artificial envelope combines moments at distinct cutoff values. Its simulation is a diagnostic. The analytic interval construction in the manuscript controls size over the continuum, subject to numerical tail evaluation.
* separate.py supplies pair upper bounds and **conservative** lower comparisons. Entries with pivot_lower zero skip that lower search. One can always randomize with fixed probability equal to size. The rectangle tests are in ../boltzmann/partial.py. The monotone test in ../statcheck improves the lower bound for a 50% floor. A trial cutoff need not globally minimize pair power to provide an upper bound.
* amplitude.py uses the raw lensing spectrum in lensing.csv, the first 199 multipoles of the lensing array from ../inputs/future-boundary-tests/angular_final.npz. The lens is independent and fixed. The null tensor amplitude is allowed from zero through 0.036. See the table in Table II for conservative achievable values.
* exit_transfer.py matches the exact normalized mode through specified transitions. It only tests transfer of a given state. The full background and state comparison are in ../phase.
* ../plots.py draws the manuscript figures without observational downloads.

## Fresh CAMB transfers and band tests

    mkdir -p ../work
    python generate.py --output ../work/angular_all.npz
    python scalar_grid.py --out ../work/scalar.npz
    python scalar_grid.py --out ../work/scalar3.npz --accuracy 3
    python shared_grid.py
    python shared_grid.py --tag refined --scalar scalar3.npz --nstep 521 --order 8
    python bands.py
    python band_upper.py
    python band_search.py

Then rerun the saved-grid commands. The intermediate grids in ../work are regenerated rather than shipped. The signed terminal response in stress_transfer.csv is common to the Boltzmann checks. For earlier response construction see ../inputs/future-boundary-tests/sky/TERMINAL_README.md. The target coupling is fixed in each test. No significance calibration is provided for scanning targets after seeing the sky.

The band tests impose a minimum scalar deficit only over a specified interval, and allow arbitrary additional suppression. The comparison has no scalar enhancement anywhere. All scalar responses remain Gaussian and independent of tensors, and all share the same transfer functions. The scalar covariance with the smallest allowed deficit dominates the others in semidefinite order. bands.py integrates this response including extra knots on interval edges and computes conservative powers on 11 windows. band_upper.py uses multipoles 2–200 and one allowed rival for each ceiling. band_search.py uses multipoles 2–30. It selects thresholds and pivots from theoretical covariances alone for two windows. For each grid the wide and narrow cells CSV files give the size calculation including the final unbounded interval. The two rows for each window are separate theoretical calibrations. No observations enter the search.

## Real likelihood check

    python planck_test.py
    python planck_test.py --tag refined
    python planck_sensitivity.py

These commands use stored model spectra. To recompute the spectra add --compute to the first and last command, then repeat the refined evaluation. The native low-temperature and low-E data archives are fetched from [Cobaya v1](https://github.com/CobayaSampler/planck_native_data/releases/tag/v1) to ../work/planck and checked with the SHA-256 values in planck_test.py. Use --path to point to another folder containing planck_2018_lowT.zip and planck_2018_lowE.zip. Neither these observations nor Cobaya are redistributed here.

Each log-likelihood difference compares with the unfiltered reference at the same background parameters. The scan_fixed_lensing rows use a common baseline correction. The shared_lensed rows recompute scalar lensing. A value of negative infinity can reflect tabulated likelihood support and is never reported as a physical exclusion. The baseline Planck test at alpha about 17,011 differs from the ideal decision experiment at 100,000. No joint fit, Bayesian evidence ratio or discovery significance is inferred.
