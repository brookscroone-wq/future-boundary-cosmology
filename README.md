# When does a smooth primordial cutoff hide a future tensor boundary?

**A test with scalar and tensor CMB spectra** · Brooks Croone · December 2026

[Read the paper (PDF)](primordial-cutoff.pdf) · [Source code](cutoff-numerics/) · [Exact benchmarks](cutoff-numerics/BENCHMARKS.md) · [Reproduce the results](#reproduce-the-results)

> **Unreviewed working paper.** I specified the comparison and requested the tests. I used OpenAI ChatGPT and Codex extensively for the literature review, derivations, test design, code, interpretation, figures and writing. The checks are automated. I have yet to verify the derivations and code independently.

## The question

Suppose the cosmic microwave background (CMB) shows less gravitational-wave power on large angular scales than expected. Could the data tell us **when** that deficit arose?

The paper compares two ways to produce it. One gives greater statistical weight to histories with a smaller final tensor amplitude. The other suppresses primordial tensor power with a smooth cutoff whose scale is free. The calculation asks how much scalar power the primordial mechanism would also have to suppress before the two explanations become distinguishable.

## What to audit

The most useful first check is **Table I and Sections V–VI**. Does one carefully chosen primordial spectrum give a valid upper bound on the power of every test calibrated across the full family? Does the proposed decision rule control false alarms between the sampled cutoff scales?

| Comparison | Reported result | Calculation |
| --- | --- | --- |
| Boundary vs. an unmodified tensor spectrum | B modes alone give 99.69% power. | [B-mode benchmark](cutoff-numerics/primary_benchmarks.py) |
| Boundary vs. the cutoff family, allowing unchanged scalars | Even with temperature and both polarizations, power is below 0.16%. | [Power bound](cutoff-numerics/core/power_bound.py) |
| Boundary vs. cutoffs that must also suppress scalars | For 50% power, the required minimum scalar share of the fractional tensor deficit lies between 48.5% and 50% at this benchmark. | [Decision rule](cutoff-numerics/statcheck/staircase.py) |

These are **forecast detection probabilities** under the boundary model at a false-alarm rate of about 0.135%. The benchmark uses Gaussian full-sky primary spectra, multipoles 2–200, fixed parameters, no noise or lensing, tensor-to-scalar ratio *r* = 0.01 and boundary strength *α* = 100,000. The scalar requirement applies at each wavenumber. The strength was chosen to make a deficit easy to detect. The model supplies no prior for it.

The forecasts provide no observational evidence for a future boundary. The separate Planck check uses low-multipole temperature and E polarization at fixed parameters and contains no observed B modes. The inflationary example establishes a match at quadratic order. Its validity with interactions remains open.

## Reproduce the results

Start in the repository root with Python 3.12. The [reproduction script](reproduce_main.py) checks the hash of the [terminal response](sky/stress_transfer.csv) from the earlier public release. It then runs CAMB at two grid resolutions and recomputes the primary comparison and the CAMB tests in Table I. No private data or precomputed sky arrays are required.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 camb==1.6.6
python reproduce_main.py
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. To repeat the run, specify a new directory with `--out audit-run-2`. The script uses two OpenMP threads.

Read the `refined` rows in `audit-run/work/`. Probabilities in CSV files are fractions.

| Output | What to check |
| --- | --- |
| `primary.csv` | For α = 100,000 and b = 0, B-mode power rounds to 99.69%. |
| `pair.csv` | At h = 0, the upper bound is below 0.16%. At h = 0.485, it remains below 50%. |
| `staircase.csv` | At h = 0.5, power exceeds 50% and the size bound is below 0.135%. |

**Scope of this source snapshot.** The PDF and analysis code are included. Precomputed arrays and generated tables for the current paper are omitted. The [component notes](cutoff-numerics/README.md) describe additional CLASS, simulation, lensing, Planck and inflationary checks. Some commands there require the full numerical archive. Use the commands above for a standalone reproduction of the main CAMB results.

## Versions and reuse

Cite the paper by title, author, date and the Git commit you used. The [analysis code](cutoff-numerics/CITATION.cff) comes from numerical supplement version 1.0.0. [SHA256SUMS](SHA256SUMS) identifies the PDF, reproduction script and terminal response.

The [earlier software release](https://github.com/brookscroone-wq/future-boundary-cosmology/tree/v1.0.0) and its [Zenodo DOI](https://doi.org/10.5281/zenodo.25079122) cover the previous tensor-transfer and B-mode forecasts only. Its original scripts and [reproduction guide](REPRODUCING.md) remain at the repository root. Use `cutoff-numerics/` for this paper.

[MIT](LICENSES/MIT.txt) covers original code and code documentation. [CC BY 4.0](LICENSES/CC-BY-4.0.txt) covers generated results and figures. The manuscript is a separate copyrighted work. See [LICENSE](LICENSE) for scope.
