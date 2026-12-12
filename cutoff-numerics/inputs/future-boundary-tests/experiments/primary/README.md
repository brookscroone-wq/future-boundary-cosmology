# Joint primary temperature and polarization check

## Question and result

Can primary T and E distinguish the two tensor spectra when their B powers
are nearly equal? We compared the endpoint family F(k) = 1/(1 + alpha T_inf^2)
to the primordial family G(k) = (1 + (qc/q)^6)^(-1/2) for q = kc/H0.
The comparison is conditional on both spectra, a specified flat background,
and a full-sky Gaussian model for multipoles 2 through 200. Tensor tilt is zero.
There is a common scalar sky in T and E, including the TE cross-spectrum.
The model has vanishing TB and EB and no scalar B. It excludes weak lensing,
other secondary anisotropies, foregrounds and instrumental contributions.

At r = 0.036 the 1,024-interval computation bounds the maximum KL divergence
to a selected smooth rival by 0.02964 nats and the power of a uniformly
sized test by 0.003164, at size Phi(-3) = 0.001349898. The coarser independent
integration gives 0.02968 and 0.003166 as rounded-up figures. A conservative
report is an upper bound of 0.32 percent under the numerical model.
The smooth null family must include the listed comparison spectra. This
bounds the ability to reject the smooth family. The comparison against an
exactly scale-invariant spectrum is a different test.

## Reproduce

Use Python 3.12, CAMB 1.6.6, NumPy 2.3.5 and SciPy 1.17.0. In this directory,
run the following commands, supplying the sky directory from the manuscript
source or [the v1.0.0 software](https://doi.org/10.5281/zenodo.25079122).
Set OMP_NUM_THREADS=2 and OPENBLAS_NUM_THREADS=1 or 2 for efficiency.
The CAMB binary transfer file is a regenerable intermediate.

    python generate.py --output angular_all.npz
    python joint.py --sky /path/to/sky
    python enclose.py --sky /path/to/sky
    python check.py --sky /path/to/sky

The file trial_knees.csv contains the first three columns of the baseline
interval table in the smooth-turnover study. Those knees were selected
by matching the B-mode shape. Holding one of them fixed in each interval
is enough to derive an upper bound. Optimality of the fit is unnecessary.
The two individual comparisons in joint.py use the representative knees
2.968465 and 13.55758. These differ slightly from the selected interval
knees, which are constant over an entire alpha interval.

A second angular calculation is reproducible as follows.

    python generate.py --accuracy 2 --output angular_all2.npz
    python joint.py --sky /path/to/sky --angular angular_all2.npz --order 4 --step .12 --output coarse
    python enclose.py --sky /path/to/sky --angular angular_all2.npz --order 4 --step .12 --output coarse/joint_intervals.csv

## Model and calculation

Each multipole has 2 ell + 1 independent, centered real Gaussian coordinates
per field. For the parity-even model the covariance decomposes into the
temperature and E-mode 2 by 2 block plus B. Read the CAMB raw C_ell tensor
transfer for temperature with the multiplier sqrt((ell-1) ell (ell+1) (ell+2)).
The E and B transfers need no such multiplier. The prefactor for all tensor
terms is pi/4 times r A_s times the squared CMB temperature in microkelvin.
We integrate the outer products of those transfer functions against the
primordial tensor weight in log wavenumber. The numerical endpoint and
quadrature prescription follow the manuscript. For q > 100 the terminal
power fraction is one. The smooth trial spectrum extends across the CAMB grid.
We calibrate the unweighted tensor auto-spectra to CAMB values. TE gets the
geometric mean of the corresponding multiplicative TT and EE corrections.
The same calibration applies to all candidate spectra, preserving positive
semidefiniteness and matrix ordering.

The file projection_checks.json reports uncalibrated discrepancies
relative to native flat-spectrum CAMB output. The maximum auto-spectrum
fractional error is below 1.7e-5 for the main run. The TE error, divided by
sqrt(TT EE), is below 3.2e-6. The alpha = 10^8 B power fractions differ from
the archived values by at most 5.1e-13. The coarser configuration changes the
headline maximum power bound by 0.0000025 in absolute probability or less.

## Why the interval result applies

A null model fixes qc, r and scalar covariance. Whiten each alternative with
the null Cholesky factor. The ordered eigenvalues of the resulting T/E block
and the B variance ratio give three scalar variance ratios, each repeated
2 ell + 1 times. This diagonalization preserves the simple-pair experiment.
As alpha increases, the tensor weight decreases pointwise. The transfer
outer products have positive-semidefinite sign. Consequently the covariance
decreases in positive-semidefinite order. Congruence by a fixed whitening
matrix preserves this order. The min-max theorem gives monotone ordered
eigenvalues even when the eigenvectors rotate.

Two upper bounds follow from the extreme eigenvalues for each alpha bin.

- The moment calculation uses Hölder's inequality on the likelihood ratio.
  For one Gaussian coordinate of variance ratio R the logarithm of its
  moment of order 1+t under the null is
  -[t log(R) + log(1 - t(R-1))]/2. The derivative in R has the sign of R-1
  on the finite-moment domain for t > 0. Each maximum is therefore attained
  at an endpoint. Add the maxima, account for multiplicity, add t log(size),
  divide by 1+t and exponentiate. Every admissible t yields an upper bound.
- The simple-pair calculation enlarges the interval experiment by taking
  each endpoint ratio most distant from one on a given side. When a ratio
  crosses one, give the experiment both extremes as independent blocks.
  Any intermediate ratio R between one and extreme E can be simulated by
  forming sqrt(a) X + sqrt(1-a) Z for a = (R-1)/(E-1), an independent unit
  normal Z, and the extreme coordinate X. Under the null this still has
  variance one. Under the alternative its variance is R. Use Z alone if
  R=1. Apply the inverse rotation and whitening for the desired simple pair.
  This map may depend on the chosen alpha, since each bound compares a
  specified alternative to a specified null. The same map acts under both
  hypotheses. The enlarged pair's Neyman-Pearson power bounds the original
  test. We compute it by signed chi-square inversion where the first bound
  exceeds 0.003. A blank or NaN in NP_upper indicates the moment bound alone
  was sufficient. The combined bound uses the smaller valid upper bound.

The r=0.036 bound extends to every smaller positive r under this fixed
background convention. Multiply each field by sqrt(r/0.036) and add an
independent scalar sky scaled by sqrt(1-r/0.036). The resulting covariance
under either hypothesis has the original scalar contribution and the
desired smaller tensor power. More information could be available from
additional observables, correlated secondary anisotropies or outside
constraints excluding some of the trial spectra.

## Outputs and validation

joint.csv gives fixed-pair distances and optimal power. joint_intervals.csv
reports both uniform ceilings. joint_check.json compares the hardest bin
from the primary run with an adaptive Fourier integral and 96-node Gaussian
quadrature. It also checks nine intermediate alternatives directly. The
bounds apply to the modeled covariance with numerical transfer errors,
without a rigorous floating-point error enclosure.

The statistical methods follow Neyman and Pearson (1933), DOI
10.1098/rsta.1933.0009, the comparison of experiments associated with
Blackwell (1953), DOI 10.1214/aoms/1177729032, and Imhof (1961), DOI
10.1093/biomet/48.3-4.419.

## Perfect subtraction of the scalar sky

The tensor-only calculation gives an observer every linear primary tensor
coefficient in T, E and B. Any known common positive tensor amplitude cancels.
Using the same knees selected for B alone, the largest interval power ceiling
is 39.36 percent. Selecting the knee for the whole tensor block tightens it
to 9.18 percent. Both bounds use the same comparison family. A different
choice of the competing model within that family improves the upper bound.
Neither upper bound estimates the power of an implemented search.

    python enclose.py --sky /path/to/sky --tensor-only
    python check.py --sky /path/to/sky --tensor-only
    python select_knees.py --sky /path/to/sky
    python enclose.py --sky /path/to/sky --tensor-only --intervals tensor_knees.csv --output refit_intervals.csv
    python check.py --sky /path/to/sky --refit

The script select_knees.py projects 321 trial knees spaced evenly in log q
and interpolates the resulting covariance to choose a knee near the minimum
KL distance from the arithmetic mean of the two endpoint covariances. The
search window is 0.85 to 1.15 times the B-selected knee. The bound uses
direct integration with each selected knee. Neither the interpolation nor
the location of a global minimum is needed for validity. The scalar-free case
does not rely on a matrix subtraction from measured spectra. The observer
receives the pure tensor fields directly, a hypothetical idealization.

The directories coarse and finer repeat projections at CAMB tensor accuracy
2 and 4. The main run uses 3. The scalar CAMB settings were fixed across the
three runs. The output name tensor_intervals.csv denotes the scalar-free
experiment using B-selected knees and refit_intervals.csv its tighter variant.
For the finer study replace angular_all.npz with angular_all4.npz, specify
--accuracy 4 for generate.py and retain the default quadrature. For the
coarse study specify --accuracy 2 and add --order 4 --step .12 at projection.
Use the original knees for all three convergence runs.

| CAMB tensor boost | Angular samples | Joint primary power bound | Pure tensor bound with reselected knees |
| --- | ---: | ---: | ---: |
| 2 | 7,411 | 0.00316584 | 0.09178613 |
| 3 | 16,746 | 0.00316340 | 0.09179516 |
| 4 | 29,862 | 0.00316398 | 0.09179496 |

The reported values are numerically evaluated upper bounds rounded to eight
decimal places. All three are evaluated at the same fixed background. The
B-mode degeneracy does not extend to unlimited angular resolution by this
argument. It also does not cover additional sources, tensor non-Gaussianity,
measurements at other epochs, or an independent determination of the initial
tensor shape.
