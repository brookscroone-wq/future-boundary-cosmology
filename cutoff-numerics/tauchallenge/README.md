# Discrete reionization stress test

This calculation keeps the future-weighted target at optical depth 0.054 and a CAMB tanh reionization width of 0.5 in redshift. It asks whether one decision rule still rejects fully linked primordial examples when the *null* uses any of the six combinations of optical depth (0.047, 0.054, 0.061) and width (0.5, 1.5). The cutoff scale can take any nonnegative value. The tensor amplitude r=0.01, coupling 100000 and all other parameters are held fixed. The observations are full-sky primary T, E and B on multipoles 2 through 30 without instrumental noise or lensing.

These six fixed histories constitute a sensitivity analysis. They give no coverage guarantee for intermediate widths or depths, arbitrary ionization histories, changes in the scalar normalization, or real survey nuisance parameters. The power is calculated only for the specified reference target.

## Calculation

At pivot b=2.34 in the reference history, whiten by the null and diagonalize the target separately in B and TE. The two scores keep only directions with smaller B power and larger TE power under the target. For each history separately and each cutoff interval [a,d], independence and covariance ordering bound the joint rejection probability by the small-B probability at d times the large-TE probability at a. The last cell extends to infinity and uses a small-B probability bound of one. Maximize over all cells and histories. Clipping the standardized lower tail at −7 and upper tail to one beyond +7 is conservative for the null. Within the central region we evaluate the weighted chi-square sums by numerical inversion and pad both null probabilities by 1e−9. This is a numerical size calculation. It does not enclose all Boltzmann and floating-point errors.

Choose thresholds using theoretical skies alone. For each ratio p_TE/p_B in {0.25, 0.5, 1, 2, 4, 8, 16}, bisect the pivot marginal level for 14 steps to target a maximum size ceiling of 0.00130. Choose the feasible pair with largest power. Repeat the final tail evaluation at 96 rather than 48 quadrature nodes per panel. The baseline and fine calculations calibrate independently. The finer grid halves the central cutoff spacing from .02 to .01, raises scalar CAMB AccuracyBoost from 2 to 3, and raises the quadrature order in the wavenumber integral from 6 to 8. Both use tensor AccuracyBoost 3. The terminal transfer function is the same signed numerical grid in both runs.

## Reproduce

With the sibling core directory containing joint.py, power_bound.py and stress_transfer.csv, run the commands below in this directory. Otherwise pass --core followed by the location of that directory. The script writes output here unless given --out. Rebuilding the transfer grids needs CAMB 1.6.6. Cached grids require Python 3.12, NumPy and SciPy.

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=2
    python tau.py
    python tau.py --fine

To regenerate the Boltzmann covariances as well, append --generate to each command. Each *_projection.csv gives pre-normalization auto-spectrum errors and TE errors in units of the geometric mean of the two autospectra. Each *_summary.csv compares the original 2.2% pivot marginals in the first row to the re-calibrated rule in the second row. All sizes and powers are probabilities. The first row is diagnostic only. Each ordinary cell table contains the pointwise envelope for the second row, including cell endpoints, marginal probabilities and the padded joint size bound.

## Common thresholds and partial scalar linkage

The third summary row uses the same rounded pair of marginal levels on both grids. The corresponding *_common_cells.csv files contain the envelopes for those levels. With full linkage use p_B=p_TE=0.00318. This pair was chosen after the theoretical baseline optimization. The ordinary and refined score matrices each come from their own reference grid. The *_nominal_check.csv files also give a diagnostic of miscalibration. The two probabilities in each row are evaluated at exactly the same b=1.55 using the original 2.2% pivot marginals. Their product, in contrast to the cell envelope, is the numerical false-positive probability for an admissible null.

For a conservative partial linkage check, add --partial, with or without --fine, after generating the corresponding transfer grid. This option uses b*=2.66. Fix a 55% minimum scalar deficit over the entire wavenumber range. Let S and T represent the scalar and tensor contributions to the temperature and E covariance blocks. For a common suppression g_b, the hardest scalar response for the large-TE event has covariance 0.45 S_0 + 0.55 S_b. To bound the rejection rate, replace the whole TE block by 0.45(S_0+T_0)+0.55(S_b+T_b). This adds the positive semidefinite difference 0.45(T_0−T_b), preserving a conservative bound and maintaining monotonicity in the cutoff. The B block retains its physical value. The ordinary and refined third rows use the same p_B=0.024 and p_TE=0.006 in the pivot envelope. The partial test is one possible lower bound on power. A value below 50% in those rows does not preclude stronger tests.

