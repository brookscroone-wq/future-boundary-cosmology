# CLASS validation and the shared-cutoff intersection test

This folder supplies a second implementation of the angular projection, a constructive low-multipole test and the materials to reproduce both. All probabilities in the data files are fractions. The calculations use model covariances. They do not fit observed maps.

## Findings

The angular transfer implementation changes, while the terminal response, comparison family and statistical inversion kernel stay fixed. CLASS v3.4.5 produces the following results for a primary, Gaussian, full-sky likelihood. The original tensor model has $q=kc/H_0$, surviving power $f_\alpha=1/(1+\alpha T_\infty^2)$, and rival $g_c=[1+(c/q)^6]^{-1/2}$. Here the subscript $c$ is the dimensionless turnover wavenumber. The tests control the false-positive rate at $\Phi(-3)=0.001349898$.

**Tensor-only modification to the initial power.** A cutoff confined to the tensor sector is hard to distinguish from the terminal model.

| Quantity | CLASS baseline | CLASS finer |
| --- | ---: | ---: |
| Number of tensor wavenumbers | 7,552 | 10,574 |
| BB divergence from scale invariance at $\alpha=17{,}011.223$ (nats) | 4.59702 | 4.59695 |
| BB divergence from a smooth cutoff at $c=2.968465$ (nats) | 0.000125464 | 0.000125453 |
| BB power against that fixed smooth competitor | 0.142906% | 0.142906% |
| Maximum three-field power ceiling with scalar fluctuations | 0.315914% | 0.315902% |
| Maximum power ceiling if the tensor fields were isolated | 9.18933% | 9.18990% |

The last two rows bound tests valid for all allowed cutoffs, using 1,024 intervals across $1\le\alpha\le10^8$ and multipoles 2–200. The three-field test includes temperature, E, B and temperature–E covariance. The scalar-containing comparison uses $r=0.036$, with the same upper bound extending to smaller positive $r$ by adding independent scalar fluctuations after rescaling. The isolated-tensor comparison uses different trial cutoffs selected in the earlier analysis. Both intervals are worst at the highest coupling. The two limits result from different data models. A test told the true tensor fields would have more information.

**A cutoff shared with scalars.** Restrict the initial spectra to carry a common feature. The same statistical ambiguity can become much less severe. The null at cutoff $c$ has tensor power multiplier $g_c$ and scalar multiplier $(1-\eta)+\eta g_c$, with $\eta$ in $[\eta_{\min},1]$. The alternative leaves scalar power unchanged and applies the terminal filter to tensors at $\alpha=10^5$. Use $r=0.01$, zero tensor tilt and only $\ell=2$–30. All other cosmological parameters are fixed. The following are achievable powers for individual tests calibrated against each named null. No union of tests is taken.

| Minimum scalar fraction | CAMB power | Finer CAMB power |
| ---: | ---: | ---: |
| 0.05 | 0.239% | 0.238% |
| 0.10 | 0.517% | 0.517% |
| 0.25 | 4.421% | 4.418% |
| 0.50 | 40.940% | 40.918% |
| 0.75 | 82.464% | 82.447% |
| 1.00 | 95.010% | 94.988% |

At $\eta_{\min}=1$, CLASS independently yields 94.985% on both grids. Those are powers against a deliberately specified shared feature, conditional on a fixed true coupling. A primordial model with different scalar and tensor histories or with independently chosen turnovers can evade this test. A temporal origin cannot be inferred.

## Why the stronger test works

For a shared cutoff the likelihood response is in opposite directions. The proposed boundary sky has a shortage of B power while retaining relatively high temperature and E power. At a selected pivot $c_*$ whiten the target by the pivot null covariance for each multipole and diagonalize the target. For B keep target-to-null ratios $R_i<1$. For the joint temperature and E block keep ratios $R_i>1$. For each block use the lower tail of

$$ S=\sum_i(1/R_i-1)\sum_m y_{im}^2 , $$

where $y$ is the transformed data. B has nonnegative weights. The temperature and E statistic has nonpositive weights. Each $i$ has $2\ell+1$ real degrees of freedom. Reject only if **both** statistics fall below their fixed thresholds.

Let $p_B(c)$ and $p_{TE}(c,\eta)$ be the null rejection probabilities for each component. Under either model B and the temperature/E block are independent because the Gaussian model has zero TB and EB. The null tensor and scalar covariance matrices decrease in positive-semidefinite order as $c$ increases. This follows from positive transfer outer products. The scalar covariance decreases with $\eta$ as well. Under the fixed test, $p_B$ therefore increases with $c$, while $p_{TE}$ decreases with $c$ and $\eta$. For a positive quadratic form, these orderings follow by congruence with its square-root matrix, ordering the eigenvalues and coupling the resulting chi-square sums. The minus sign reverses the temperature/E ordering.

For every $c\in[u,v]$ and $\eta\ge\eta_{\min}$ this implies

$$ P_{c,\eta}(\mathrm{reject})\le p_B(v)\,p_{TE}(u,\eta_{\min}). $$

At the final interval $[5,\infty)$ set the B factor to one. This bound covers every cutoff within the numerical projection model. At each interval endpoint the code keeps the test fixed, recomputes the covariance in the pivot coordinates and obtains the weighted chi-square distribution by diagonalizing the score under the new covariance. It does not reoptimize the test on each interval.

For the full shared feature at pivot 2.23 the simple level $\Phi(-3)$ on both components gives 68.316% power on the fine CLASS run. This calibration leaves most of the permitted false positives unused. Choosing pivot 2.34 and marginal levels 0.022 each gives component powers 0.9733135 and 0.9758926. Their product is 0.9498494. The maximum interval size bound is 0.00118833 with 0.01 spacing and 0.00123905 with 0.02 spacing on the other CLASS grid. The limiting interval starts at 1.96. A separate CAMB projection with the closest available pivot, 2.34044038, gives size at most 0.00129901. All twelve CAMB tests in the partial table pass the size constraint. Design choices were explored on theoretical covariances only. The pivots, marginal levels and exact null family must be fixed before using an observed sky. Scanning or selecting a favorable null family after inspecting observations requires additional calibration.

The calculation uses signed quadratic-form inversion at 48 and 96 quadrature nodes, requiring agreement within $10^{-8}$ in size and power. Extreme tails more than seven standard deviations below the mean are bounded using the CDF at minus seven. The remote upper tail uses one. The code adds $10^{-9}$ to each marginal null probability, capped at one. These are numerical checks rather than formal floating-point certificates. Simulations of 500,000 sufficient-statistic draws per law give 0.949294 power and 0.001210 artificial limiting-interval size in the fine CLASS experiment. The CAMB figures are 0.949504 and 0.001334. The artificial null combines the two favorable endpoint laws, and need not occur at any one physical cutoff. Simulations use a common seed across runs.

## Numerical methods and sensitivity

The standalone exporter links to unmodified CLASS. It reads the flat-space transfer functions, native angular covariances and wave numbers through the C headers. The temperature transfer includes all three scalar temperature sources for the scalar runs. Standard CLASS conventions give $4\pi\int d\ln k\,\mathcal P(k)\Delta_X\Delta_Y$. Integration uses cubic interpolation of signed transfers in $q$, with Gaussian quadrature in $dq/q$ and extra knots around zeros of the terminal transfer. The terminal filter is unity above $q=100$, consistent with the original calculation. No multiplicative matching to CAMB is performed.

The integration with the flat tensor spectrum recovers native CLASS TT, EE, BB within $4.1\times10^{-6}$ at baseline and $1.1\times10^{-6}$ on the fine grid. The CLASS flat BB quadrupole differs from CAMB by about 0.03%. The largest BB discrepancy over the full band is about 0.55%. These absolute differences can exceed the small residual between the two candidate shapes. The comparison uses both shapes through the same solver in each run. Subtracting a prediction from one code from the other code's prediction would be unsafe. The finer CLASS scalar integration independently recovers its native TT and EE through $\ell=30$ within $2.0\times10^{-6}$. The sparse scalar run has 10% TT reconstruction error and is retained solely as a failed resolution check. Its native scalar output is used where only unmodified scalar angular spectra are needed. Use scalar2 or scalar3 when projecting a modified scalar spectrum.

The baseline follows the original background with $h=0.674$, $\Omega_m=0.315$, $\omega_b=0.0224$, $\tau=0.054$, $Y_{\rm He}=0.2454$, $N_{\rm ur}=3.044$, $A_s=2.1\times10^{-9}$, $n_s=0.965$. CLASS uses synchronous gauge, exact tensor treatment, Recfast and its CAMB-like ionization model with width 0.5. No lensing, mask, instrumental noise, foregrounds or fit of other cosmological parameters is included. Parameter files and achieved ionization optical depths are included.

For a separate B-only sensitivity study in robust.py, choose trial knees using 129 logarithmic anchors, then project the selected rival directly at each of 1,024 intervals. The largest power ceiling is 0.2870% for optical depth 0.047 and 0.3451% for 0.061. A reionization width of 2 gives 0.3082%. The comparison holds the ionization history common to both models in each experiment. These checks do not marginalize over histories. The HyRec and one 0.06 eV neutrino variants change the observed transfer only. The massless terminal transfer remains fixed, so the massive case tests a partial response. Different numerical upper bounds alone do not imply that a given level is achievable.

For tensor tilt $n_t$, robust.py multiplies both tensor spectra by $h_k=(k/k_p)^{n_t}$ with $k_p=0.05\,\mathrm{Mpc}^{-1}$. The target also uses $\alpha(k)=\alpha_p h_k$ to keep the physical terminal kernel fixed with scale. The largest B-only ceilings are 0.2996% for $n_t=-0.04$ and 0.3307% for $n_t=+0.04$. The extra base_pairs.csv rows instead hold dimensionless $\alpha$ constant and are shape-only controls. The precise 0.32% headline applies to the specified zero-tilt and fixed reionization model.

## Reproduction

The fast commands below need Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Work from this directory. The two commands use saved small covariance tables. They reproduce the strengthened intersection results, the interval tables and the simulation. Use a working copy if preserving supplied files.

    export OPENBLAS_NUM_THREADS=1
    python intersection.py
    python partial.py

To recalculate all CLASS outputs, use a Linux machine with a C/C++ compiler, make and about 1 GB of free disk space. The package source digest below was verified for this run. Use a virtual environment for dependencies.

    python -m pip install numpy==2.3.5 scipy==1.17.0 setuptools cython wheel
    python -m pip download --no-deps --no-build-isolation --no-binary=:all: classy==3.4.5.0
    echo "f971a2c85f769acd18f637ac12636fe18244563fa8a9d769838981ddd08babda  classy-3.4.5.0.tar.gz" | sha256sum -c -
    tar xf classy-3.4.5.0.tar.gz
    sh build.sh classy-3.4.5.0
    export OPENBLAS_NUM_THREADS=1
    python run_class.py --data grids scalar scalar2 scalar3 coarse base fine low_tau high_tau wide hyrec massive
    python crosscheck.py --data grids --full base fine
    python crosscheck.py --data grids --order 10 base
    python crosscheck.py --data grids coarse low_tau high_tau wide hyrec massive
    python shared_cutoff.py --data grids
    python intersection.py --data grids
    python robust.py --data grids

The run_class.py script sets OMP_NUM_THREADS=2. The source tree must stay in its build location for CLASS to read reference data. To regenerate compact CAMB inputs from the Stage 1 core tables, use the following commands with the path to the folder containing shared.npz and refined.npz.

    python partial.py --core ../core
    python intersection.py

**Files.** The main results are tables/intersection_summary.csv, partial_summary.csv, shared_summary.csv and robust_summary.csv. The files ending in joint_intervals.csv and tensor_intervals.csv contain the main three-field and isolated-tensor ceilings. The inversion column is intentionally blank or NaN where the independent moment bound already suffices. Each bracket table gives the marginal bounds and their product for one test. The small scores files store model covariances, not draws from observed maps. The full CLASS transfer arrays can be regenerated from source.

**Provenance.** The inputs folder contains the original signed response, a BB-only extract of the CAMB baseline, the earlier comparison-knee tables, the statistical decision kernel, and truncated CAMB model covariances. Original software and results by Brooks Croone, [Future Boundary Cosmology, v1.0.0](https://doi.org/10.5281/zenodo.25079122). The comparison and interval methods are later research additions. Original license texts are included. The second Boltzmann implementation independently checks the angular part of the pipeline. It shares the terminal transfer and the numerical decision kernel with the earlier analysis.

## Technical sources

- J. Lesgourgues, [The Cosmic Linear Anisotropy Solving System I. Overview](https://arxiv.org/abs/1104.2932) and [CLASS III. Comparison with CAMB for LambdaCDM](https://arxiv.org/abs/1104.2934). See also [CLASS source](https://github.com/lesgourg/class_public). This study uses the C/C++ code from the classy 3.4.5.0 source distribution. The source-level references are include/transfer.h, source/harmonic.c and source/input.c.
- A. Lewis, A. Challinor and A. Lasenby, [Efficient computation of CMB anisotropies in closed FRW models](https://arxiv.org/abs/astro-ph/9911177). The study uses the CAMB 1.6.6 implementation as its comparison.
- S. Seager, D. Sasselov and D. Scott, [A new calculation of the recombination epoch](https://arxiv.org/abs/astro-ph/9909275), and N. Lee and Y. Ali-Haïmoud, [HYREC-2](https://arxiv.org/abs/2007.14114).
- J. P. Imhof, [Computing the distribution of quadratic forms in normal variables](https://doi.org/10.1093/biomet/48.3-4.419). The test construction here is a model-specific application of independent blocks and monotone quadratic-form comparisons.

