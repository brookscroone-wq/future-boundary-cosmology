# Exact inputs for the manuscript

The numbers below specify calculations, not measured cosmological parameters. Probabilities in CSV files are fractions. All comparisons use the lower normal tail at −3 for the size unless a separate internal pivot level is named. The power bounds refer to discrimination of probability laws.

## Which turnover is being used?

| Use | Full numerical input | Source |
| --- | --- | --- |
| Main boundary model | alpha = 100000, r = 0.01 | core/refined.npz |
| Reference comparison for the ideal B sky | b = 0 | primary_benchmarks.csv |
| Fig. 1 and refined joint comparison | b = 3.9865886514553526 | primary_benchmarks.csv, grid refined |
| Inflationary and alternative state examples | b = 3.9865886514554 | pump/fine.json, scalarcheck/tensor_state.py |
| Coarser joint grid | b = 4.010956234361446 | primary_benchmarks.csv, grid shared |
| Separate B-only fit | b = 3.9970154240196485 | priority/controls.csv, Dust_6 |
| Second benchmark and Planck likelihood | alpha = 17011.2230021, b = 2.968465 | primary_benchmarks.csv, core/refined_planck.csv |
| CAMB global and one-decade score pivot | b = 3.4567931663555225 refined, 3.423253015956869 baseline | statcheck/staircase.csv, staircase_band.csv |
| CLASS pivot for the two scores | b = 3.45 | statcheck/staircase_class.csv |
| Full linkage rectangle, original CAMB | b = 2.3404403800706626, both levels 0.022 | boltzmann/tables/intersection_summary.csv |
| Reionization recalculation | b = 2.34, both levels 0.022 or 0.00318 | tauchallenge/fine_summary.csv |
| Free amplitude at alpha = 100000 | b = 2.23, r_c = 0.0095, 0.009, 0.008 for lensing fractions 0, 0.1, 1 | core/refined_amplitude.csv |

Upper bounds in Table I use a specific member of each null family. The CAMB scales are in statcheck/pair.csv and pair_band.csv. The corresponding CLASS values are in staircase_class.csv. Their scales can differ from the pivot of the constructive rule. The two score statistics use a floor of −0.70, intercept −0.09 and slope 0.37. The 211 right endpoints are −2 + j/40 for j = 0 through 210. The two extra grid nodes at 2.23 and 2.968465 tighten the bound in adjacent intervals. The node deletion test checks the maximum, pivot and achieved power in both cases.

## Short-wavelength sensitivity in Section VI.C

Use q_U = 8 and the refined joint scale. For q below q_U the fractional departure from g is bounded by xi = 2.3e−8. For wavenumbers at or above q_U the absolute departure from 1 is bounded by xi times g plus w. Both spectra have the same reference scalar component. The order10 grid of tail_envelope.csv gives these two main alternatives.

| CSV label | w | CAMB ceiling in percent |
| --- | --- | --- |
| one_percent_decay_2 | 0.01 (8/q)^2 | 0.176414 |
| one_percent | 0.01 | 16.0672 |

The other transition scales and two additional tolerances are supplementary sensitivities. The original_deficit option takes w = 1 − g and allows symmetric deviations from unity. The one_per_mille option takes w = 0.001. These are imposed tolerances on primordial power. None is a prediction of the effective theory. The bound holds even for a test designed for one specific continuation. The composite test in Section VI.B has different calibration requirements.

The CAMB moments contain the target, g and three high-q integrals per transition scale in the order specified by tail_envelope.py. The CLASS moments contain the target and both endpoints of the two main envelopes. The two solvers use the same terminal response. The fixed end of the transfer integral is a numerical prescription.

To rebuild these moments from fresh transfer functions, follow the core and boltzmann guides and run the following commands from the supplement root in a working copy.

    python tail_envelope.py --angular work/angular_all.npz --save tail_moments.npz
    python tail_class_check.py --grids boltzmann/grids --save tail_class_moments.npz

The second command uses the CLASS grids base, fine and scalar3. It also checks the first calculation with a different generalized eigenvalue solver and an inversion on a displaced Laplace contour. The two orders of CAMB quadrature test integration of a common set of transfer functions. No check here is a proof of stability to a change of the underlying cosmology.
