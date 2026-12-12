# Power bounds for an unknown primordial cutoff

These scripts recompute the headline comparison and an improved monotone test from saved covariance arrays. They use NumPy and SciPy. Each comparison fixes the boundary target at alpha = 100,000 and r = 0.01. The same fixed tensor amplitude is used under the rival. No observed sky enters the choice of test. Use a separate output directory to keep the archived numbers intact.

## Run

The first script needs the core directory containing shared.npz and refined.npz. Specify its path explicitly. The second can use the two compact tables in the moments folder.

    python staircase.py --core ../core --out rerun
    python staircase_band.py --tables moments --out rerun

To repeat the independent Fourier inversion with a different half-period, append --half-period 65. The default is 50. The upper bounds and achieved powers agree across these settings to better than 1e-9. Full regeneration of the band moments uses the bands.py projection, the two core arrays, and the regenerated scalar grids scalar.npz and scalar3.npz in the work folder beside core. Follow the angular transfer guide, then run the command below. The core folder and its neighboring boltzmann folder are needed for regeneration.

    python staircase_band.py --core ../core --cache new_moments --out from_transfer

## Statistical model

A test rejects the primordial origin if the standardized B score X is small and the standardized temperature–E score Y sufficiently large. Each is centered and scaled by its own mean and standard deviation under the target. The scores use multipoles 2 through 30 and a pivot at the nearest stored cutoff to 3.45. At that pivot whiten each block by the rival covariance and diagonalize the target. In the whitened target basis with variance R, the B coefficient is max(1/R−1,0), and the temperature–E coefficient is max(1−1/R,0). The two scores are independent in the full-sky parity-symmetric Gaussian model.

Take x_j = −2 + j/40 for j from 0 through 210, with the first bin extending to minus infinity. Reject when x_(j−1) < X ≤ x_j and Y exceeds max(−0.70,−0.09+0.37x_j). At X above the final edge, accept. These constants were selected by exploring monotone rejection regions on theoretical covariances. A separate sensitivity run at h = 0.495 uses the other constants recorded in staircase.csv. Each rule is preselected in the statistical experiment. Choosing among them after viewing measurements would need new calibration.

For any cutoff interval, charge the B distribution to the right endpoint and the temperature–E distribution to the left endpoint. For the last interval replace the B score U by zero, its smallest possible value. The upper envelope of the false-alarm probability is the sum of these B bin probabilities times the corresponding temperature–E survival probabilities. Although a single bin probability need not be monotone, the full event is decreasing in X and increasing in Y. The endpoint bound follows by coupling identical squared normal variates in ordered score eigenvalues. It applies to arbitrary extra suppression of the scalar power above the minimum deficit. It needs independence between B and temperature–E, the common transfer model, and the absence of scalar enhancements. The highest cell ceiling must be below the one-sided normal tail at 3 (approximately 0.001349898).

The all-scale 50% working bracket is 0.485 to 0.50. The analogous bracket on [0.5,5] is 0.49 to 0.51. Tighter rows in pair.csv and staircase.csv have little numerical margin. The power upper bound uses the Neyman–Pearson test against one admissible rival over all multipoles 2 through 200. Any valid test of the composite null must be valid against that member. The saved tables are sufficient to reproduce the argument without assuming that this member minimizes power.

## Numerical check

The CDF is computed independently of the earlier direct characteristic-function quadrature. Standardize each signed sum of chi-squares to mean zero and unit variance, writing v_i for each resulting weight and n_i for its degrees of freedom. For a standardized threshold z, integrate the Fourier series of the periodic indicator of (z−T,z) with period 2T. At angular frequencies m pi/T only odd m contribute. The characteristic function is available in closed form. For |z| ≤ 10, the indicator differs from the true left-tail event only for |Y| ≥ T−10. The implementation bounds this probability by exponential moments at ±1.5. The absolute characteristic function is log-concave in log frequency. At the last retained harmonic M, its modulus A and negative logarithmic slope D give an omitted series bound 2A/(pi D). This follows by bounding the sum with an integral of the decreasing envelope. The script adapts M until the two bounds together are below 5e-12. The nominal size calculation pads each CDF upward by 1e-9. Extreme standardized arguments are treated conservatively for upper bounds.

These are numerical checks. They do not enclose floating-point error or uncertainty in transfer functions. The interval and truncation arguments are conditional on the specified Gaussian experiment. Numerical CDF errors are distinct from uncertainties in inferred power after critical-value inversion. All runs here use model covariances only.

## Independent CLASS replication

The cached CLASS check uses a second angular solver with the same signed terminal response. It projects native spectra with a separate linear-q integration. The scalar quadrature explicitly includes all four band edges and 6 or 8 Gauss nodes per panel. The tensor integration uses the earlier CLASS comparison kernel. No rescaling to the native autospectra occurs. The summary reports scalar auto relative and scalar TE normalized errors through multipole 200. These figures refer to the unfiltered spectrum.

    python staircase_class.py --tables moments --out rerun

To regenerate the reduced input tables, first create base.npz, fine.npz, scalar2.npz and scalar3.npz as described in the boltzmann guide. Use their common folder as CLASS_DATA in this command.

    python staircase_class.py --source ../boltzmann --data CLASS_DATA --cache new_moments --out from_class

The null cutoff grid runs from 0 to 6 in steps of 0.02 or 0.01, including the pivot of 3.45. The last cell extends to infinity. Each grid separately defines the score weights and means. The extra upper bounds evaluate the full-sky simple pair at 3.47, 3.49 or 3.60, as indicated in the table. The reduced tables contain those pairs and all lower-test covariance endpoints. Their inputs reflect the same underlying model as the CAMB forecasts.

## Same decision rule under all four projections

    python staircase_frozen.py --core ../core --tables moments --out rerun

This check freezes the whitening, weights, means, standard deviations, and cut values from refined CAMB, separately for each of the two prespecified null families. It applies each frozen rule to both CAMB and both CLASS projections. The dimensionless CLASS spectra are converted to raw microkelvin squared by multiplication by (2.7255 million) squared. The 50% global and 51% wide-band scalar floors remain distinct hypotheses. The resulting inequalities require the specified transfer model, and the four projections sample only numerical variation. A continuum of alternative cosmological parameters is not covered.

## Monte Carlo in map covariance coordinates

    python staircase_mc.py --core ../core --out rerun

This script evaluates the fixed global 50% floor test on the refined CAMB grid by a different route. It samples the B energies and the temperature–E sample covariance via a two-dimensional Wishart factorization. There are four million realizations under the target and another four million at the most constraining artificial cell. The latter combines the B covariance at the right endpoint with the temperature–E covariance at the left endpoint. Its frequency is an implementation check. Uniform size control follows from the endpoint inequality. A preliminary one-million run (add --draws 1000000) used the same seed. The limiting-cell count there was 2.14 Monte Carlo standard errors above its expectation, motivating the larger check. The samples overlap and cannot be pooled.
