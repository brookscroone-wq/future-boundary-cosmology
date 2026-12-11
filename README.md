# Future boundary cosmology

Research software accompanying *Can a future boundary be distinguished from primordial initial conditions? A tensor calculation and an identifiability criterion* (manuscript revision 3, 10 December 2026).

The code follows primordial gravitational waves to future conformal infinity, applies a quadratic penalty to their final amplitude, and projects the resulting spectrum onto full-sky CMB B-mode polarization using CAMB. It computes expected log-likelihood ratios and simulates detection probabilities. The tables contain theoretical forecasts under the assumptions of the manuscript. All results can be inspected without installing software.

## Inspect a result

| Question | Calculation | Output |
| --- | --- | --- |
| What happens to the long-wavelength tensor modes? | [Perfect-fluid evolution](tensor_example.py) | [Transfer plot](tensor_figure.pdf) and [table](tensor_transfer.csv) |
| What would an ideal polarization sky measure? | [Sky projection](sky/project_sky.py) | [Forecast plot](sky_forecast.pdf) and [angular spectra](sky/final_stress_spectra.csv) |
| What coupling gives 50% detection probability? | [Likelihood and power](sky/calculate_sky_power.py) | [Fixed-amplitude crossings](sky/final_power_thresholds.csv) |
| How do reionization and tensor amplitude affect the forecast? | [Optical-depth check](sky/reionization_check.py) and [amplitude fit](sky/profile_lensing.py) | [Reionization responses](sky/reionization_check.csv) and [lensing profiles](sky/profile_lensing.csv) |
| What changes when the search scans the coupling? | [Monte Carlo calibration](sky/scan_calibration.py) | [Grid calibration](sky/scan_calibration.json) and [paired validation](sky/scan_paired.json) |

For example, the primary-only calculation with fixed tensor amplitude and reionization gives 50% detection probability at a dimensionless coupling of about 17,011 for a one-sided false-positive rate of 0.135%. In the Gaussian lensing example with a tensor-to-scalar ratio of 0.001, fitting the reference tensor amplitude gives a peak expected separation of 4.23 nats across the scanned range. These numbers answer different statistical questions.

## Run a quick check

Use Python 3.12. From the repository root, on Linux or macOS:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python covariance_check.py
python sky/plot_forecast.py
```

The first script prints a seeded check of the Gaussian covariance identities. The second rebuilds the sky forecast figure from the included tables. The numerical reference output for the first script is in [covariance_check.json](covariance_check.json).

## Reproduce the full calculation

The [reproduction guide](REPRODUCING.md) gives the commands for each table, figure and simulation. Start with the supplied endpoint grids to reproduce the sky projection. Regenerating those grids also requires GNU C++ with OpenMP on Linux or WSL. The high-resolution CAMB transfer matrix and compiled solver are generated locally. For a shared machine, setting `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` limits the threads used by the numerical libraries.

## Provenance

The calculations were developed with OpenAI Codex. CAMB is installed separately as a dependency. The model parameters follow the Planck 2018 reference cosmology specified in the manuscript. Numerical checks and precision settings are documented in the [angular projection notes](sky/SKY_README.md) and [terminal transfer notes](sky/TERMINAL_README.md).

## Citation and reuse

Brooks Croone. *Future Boundary Cosmology: Tensor transfer and CMB B-mode forecasts*, version 1.0.0. Zenodo. [DOI 10.5281/zenodo.25079122](https://doi.org/10.5281/zenodo.25079122). Software citation metadata is available in [CITATION.cff](CITATION.cff).

The code is available under the MIT License. Generated tables, simulation results, and figures use Creative Commons Attribution 4.0 International. [License terms](LICENSE)
