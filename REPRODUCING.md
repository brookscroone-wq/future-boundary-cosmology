# Reproduce the calculations

The reference calculation used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and CAMB 1.6.6. A fresh Python environment can install these from the root `requirements.txt`. A GNU C++ compiler with OpenMP is needed only to regenerate the independent terminal-stress grid and its checks. All angular projections can instead read the included grid. The CAMB transfer matrices are regenerated from the inputs below. The numerical steps run locally.

1. From the archive root, regenerate the perfect-fluid figure and table, background sensitivities, periodic-box and Monte Carlo checks.

       python tensor_example.py
       python background_checks.py > background_checks.json
       python box_information.py > box_information.csv
       python covariance_check.py > covariance_check.json

2. From sky/, reproduce the supplied signed endpoint grids if desired. The main grid includes massless neutrinos and photons freed at z=1090. The third command builds the perfect-fluid comparison.

       python terminal_stress.py --output stress_transfer.csv
       python terminal_stress.py --photon-decoupling -1090 --output stress_neutrino_only.csv
       python make_fluid_endpoint.py --tensor-directory .. --output fluid_endpoint.csv

3. In sky/, compute the CAMB transfer and the scalar lensing reference. Then calculate angular power spectra, information thresholds, and exact test power.

       python generate_sky.py --accuracy 3 --lens --check-template stress_transfer.csv --output angular_final.npz
       python project_sky.py --angular angular_final.npz --endpoint stress_transfer.csv --cutoff 100 --order 6 --max-step .06 --out final_stress
       python project_sky.py --angular angular_final.npz --endpoint fluid_endpoint.csv --cutoff 160 --order 6 --max-step .06 --out final_fluid
       python calculate_sky_power.py --angular angular_final.npz --endpoint stress_transfer.csv --out final_power
       python sky_scenarios.py --angular angular_final.npz --endpoint stress_transfer.csv --order 6 --max-step .06 --output sky_scenarios.csv
       python plot_forecast.py

4. Independent numerical checks, also from sky/.

       python check_camb.py fluid_endpoint.csv stress_transfer.csv > camb_direct.csv
       python validate_stress.py > stress_checks.json
       python photon_opacity_check.py > photon_checks.json
       python validate_sky_power.py > sky_power_validation.json
       python validate_threshold.py --angular angular_final.npz --endpoint stress_transfer.csv --alpha 17011.2 > threshold_validation.json

The threshold simulation reuses the same baseline Gaussian draws in both hypothesis tests. Monte Carlo fractions can vary within the quoted simulation uncertainty with numerical resolution. [Sky projection](sky/SKY_README.md) and [terminal transfer](sky/TERMINAL_README.md) describe the quadrature, endpoint checks and angular integration. On a shared machine, OMP_NUM_THREADS=2 and OPENBLAS_NUM_THREADS=1 are convenient performance settings.

## Revision 3 nuisance and search checks

The additional scripts run from sky/. The projection input angular_final.npz is generated in step 3 above.

    python reionization_check.py --angular angular_final.npz --endpoint stress_transfer.csv --output reionization_check.csv
    python profile_lensing.py --angular angular_final.npz --endpoint stress_transfer.csv --output profile_lensing.csv
    python scan_calibration.py --templates scan_templates.csv --output scan_calibration.json
    python scan_paired_check.py --templates scan_templates.csv --output scan_paired.json

The first command changes the reference optical depth or tanh duration while holding the alternative sky fixed. Its final column gives the best common reference amplitude for that choice of history. It uses no optical-depth prior or EE data. The second command minimizes the ensemble KL distance over the reference tensor amplitude at each coupling and bounds the largest minimized distance over the interval. This measures information, not test power. The third command calibrates a finite search over the coupling using independent calibration, validation and alternative skies, with the other parameters fixed. With the supplied projected templates, no CAMB run is required for this command. To regenerate these templates, supply --templates new_scan_templates.csv --angular angular_final.npz --endpoint stress_transfer.csv, choosing a new CSV path.

The last command checks the scanned 50%-power crossing on new skies, using the analytically calibrated pre-specified test as a control variate. Its reported interval measures Monte Carlo uncertainty only.
