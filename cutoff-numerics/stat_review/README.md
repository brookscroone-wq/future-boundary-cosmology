# Audit of statistical distinguishability

## Findings

No sign, multiplicity, whitening or quantifier error was found in the earlier primary T/E/B bound. The evidence concerns a specific full-sky, Gaussian, parity-even model on multipoles 2 through 200, with fixed transfer functions and a common scalar covariance where present. The false-positive limit is \(p_0=\Phi(-3)=0.001349898\ldots\). It applies separately to **every** smooth primordial cutoff \(q_c\) under the null. The upper bound is on the probability of rejection when the boundary model is true. It does not estimate posterior probability, the false-positive rate of a real search, or the likelihood of a causal interpretation.

This audit reprojected the 1,024 coupling intervals twice from the same CAMB output, changed the T/E eigensolver and replaced numerical quantile inversion by an independent upper bound. A new check controls both Fourier truncation and final-stage arithmetic. It also produces complementary examples of specific tests with attainable power.

| Primary fields observed | Previous numerical upper bound | Padded, interval-checked ceiling |
| --- | ---: | ---: |
| T/E/B including scalar T/E at \(r=0.036\) | 0.003163403 | 0.003163934637 |
| Hypothetical, perfectly isolated tensor T/E/B | 0.091795158 | 0.091807862751 |

Entries are probabilities. Both maxima occur in the final interval \([98{,}217{,}188.919,10^8]\) with rounded left endpoint. For physical T/E/B at smaller \(r>0\), scale the \(r=0.036\) experiment by \(\sqrt{r/0.036}\) and add independent Gaussian scalar noise of covariance \((1-r/0.036)C_{\rm scalar}\). This simulates the smaller-\(r\) experiment under either law. The isolated-tensor ratios cancel any common positive amplitude.

**Scope of the arithmetic guarantee.** The interval proof begins at the integer ratio brackets in brackets.npz. Floating point evolution, CAMB, quadrature, whitening and construction of the brackets remain numerical. The brackets include at least \(10^{-6}\) absolute padding on each side of both computed ratios, much larger than the observed cross-projection change below \(9.12\times10^{-9}\). This padding is a sensitivity allowance. It does not prove coverage of all physical, Boltzmann or interpolation errors. In particular, the projection checks share the same transfer samples and the same \(q=100\) endpoint convention.

## Why a single rival suffices in each interval

Write \(P_\alpha\) for the target and \(Q_c\) for an allowed primordial law. Every test \(\psi\in[0,1]\) with \(\sup_c E_{Q_c}\psi\le p_0\) is also a test of the simple pair against any chosen \(Q_c\). This remains true for a scan over \(\alpha\) if the scan itself controls the specified size. Selecting the comparison scale from theoretical covariances is legitimate. Choosing it after looking at the data and keeping an unadjusted size would be a different operation.

Within one interval use a fixed reference covariance for each multipole. The target covariance decreases in the positive semidefinite order because the primordial weight decreases inside a positive integral of transfer outer products. Whitening by that fixed reference preserves the order. Each ordered eigenvalue therefore decreases. Rotation may depend on the particular target because this is a bound on a simple-pair problem. The null remains standard Gaussian. Each eigenvalue occurs \(2\ell+1\) times in real coordinates, and the T/E block retains the cross-covariance.

Given a bracket of ratios, give an artificial experiment the lowest ratio below one and the highest above one if present, using independent copies when it straddles one. If a ratio \(R\) lies between 1 and an extreme \(E\), then \(\sqrt a X+\sqrt{1-a}Z\), with \(a=(R-1)/(E-1)\) and independent standard normal \(Z\), realizes that ratio. The same map is applied under both laws. Discard unused blocks. This is a direct comparison of experiments in the sense of [Blackwell (1953)](https://doi.org/10.1214/aoms/1177729032). It allows the entire interval to be bounded from the artificial pair.

## Positive Fourier upper bound

This calculation uses a likelihood-ratio positive-part transform, related to a call-option payoff and to the hockey-stick divergence. It is independent of the signed chi-square inversion used in the earlier forecast.

For \(L=dP/dQ\), any \(y\in\mathbb R\) gives the standard testing dual bound
\[
 E_P\psi\le e^y p_0+E_Q[(L-e^y)_+] .
\]
This follows by writing \(L=e^y+(L-e^y)\) and using \(0\le\psi\le1\). For the enlarged Gaussian pair, write \(d_i=R_i-1\), with multiplicities \(n_i\). For complex \(z=t+iu\) such that \(t>0\) and \(1-td_i>0\) for all \(i\),
\[
 M(z)=E_Q L^{1+z}
 =\exp\left[-\frac12\sum_i n_i\{z\ln(1+d_i)+\log(1-zd_i)\}\right].
\]
The principal complex logarithms have strictly positive real arguments in the sense \({\rm Re}(1-zd_i)>0\). The simpler Hölder ceiling is \((p_0^t M(t))^{1/(1+t)}\).

For cells where that bound is too loose, define \(h_t(x)=e^{-tx}(1-e^{-x})\,1_{x>0}\). The periodization \(\sum_j h_t(x+jA)\) majorizes \(h_t(x)\) for every positive period \(A\), because all added terms are nonnegative. Its Fourier coefficients are \(1/[A(t+im\omega)(1+t+im\omega)]\) with \(\omega=2\pi/A\). The series converges absolutely. Substituting \(x=\ln L-y\) into the dual bound yields, for any integer \(K>0\),
\[
 E_P\psi \le e^y p_0 + \frac{e^{-ty}}{A}
 \left\{
 \sum_{m=-K}^{K}\frac{M(t+im\omega)e^{-im\omega y}}
 {(t+im\omega)(1+t+im\omega)}
 +\frac{2|M(t+iK\omega)|}{K\omega^2}
 \right\}.
\]
The sum is real by conjugacy. Each moment factor decreases in modulus with \(|u|\), and \(\sum_{m>K}m^{-2}\le 1/K\). These facts give the explicit tail term. There is no unaccounted aliasing error on the upper side because the periodized payoff is a majorant. Choosing \(A,t,y\) by floating-point search cannot invalidate the bound. The selected values are checked again in ball arithmetic.

The 96-bit Arb run used 128 positive frequencies in 35 joint cells and 23 isolated cells, and the simpler moment bound elsewhere. The final two cells of each series were checked again at 144 bits and 192 frequencies, yielding the same 12-decimal upward bounds. The procedure uses ideas from existing transform and statistical literature. It makes no claim that Fourier damping, the likelihood-ratio dual, or periodization is new.

## Attainable tests on B modes

contrast.py studies a directional log-power statistic on the same numerical sky. Each of the three specified alternatives uses its own preselected weights. Write \(Y_\ell\) for the sum of squares of B coefficients divided by the corresponding flat-reference variance. The angular power fraction \(F_\ell\) then gives \(Y_\ell=F_\ell\chi^2_{2\ell+1}\). The centered log statistic
\[
 S=\sum_\ell b_\ell[\ln(Y_\ell/2)-\psi_0(\ell+1/2)]
\]
equals \(\sum b_\ell\ln F_\ell\) plus a fixed sum of centered log-gamma variables. Here \(\psi_0\) is the digamma function. The weights sum to zero, so a common rescaling cancels. For exact scale invariance in implementation, set the last coefficient to the negative sum of the others or use differences from the last term. A minimum-norm point in the convex hull of standardized log-spectrum residuals suggests a separating direction. Its optimality is unnecessary.

For a given direction, \(G_\ell\) is the smooth angular power and \(z=\log q_c\). Put \(u=q_c^6/(q^6+q_c^6)\). Then
\[
 (\log G_\ell)''=-18E[u(1-u)]+9\,{\rm Var}(u)\in[-4.5,2.25],
\]
where weights are proportional to the positive angular kernel times the smooth transfer. The error of linear interpolation on an interval of width \(\Delta z\) in the projected log contrast is bounded by \(4.5\|b\|_1(\Delta z)^2/8\). The code adaptively refines intervals that could contain a smaller contrast. At the left tail use the smallest sampled \(q\) to bound the departure of the smooth transfer from unity. At the right tail factor out \(q^3/q_c^3\), cancel the common normalization and bound the residual by the largest sampled \(q\). Both endpoint limits are covered. The CDF of the log-gamma contrast is evaluated by characteristic-function inversion and checked by doubling the integration range and increasing quadrature order.

| True coupling | Constructed B-only power | Size |
| --- | ---: | ---: |
| 17,011.223 | 0.00135529 | 0.00134990 |
| \(10^6\) | 0.00135456 | 0.00134990 |
| \(10^8\) | 0.00142731 | 0.00134990 |

These are numerical lower-bound examples for individual pre-specified alternatives, not interval-certified power and not a simultaneous scan. The small excess over size is consistent with a real but very weak shape difference. Their weakness does not constrain other tests from above. The upper bound is the central result.

## Reproduction

Run from this folder with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and python-flint 0.9.0. Keep assertions enabled. The included compact brackets are sufficient for the final-stage proofs.

    python -m pip install python-flint==0.9.0
    python certify.py
    python certify.py --prec 144 --terms 192 --last 2 --out high_precision.csv

The preceding projection uses the earlier **future-boundary-tests** archive as a dependency. Replace BASE below by an absolute path to its extracted root and GRID by a path to angular_all.npz, regenerated with the earlier experiments/primary/generate.py and CAMB 1.6.6. Limit BLAS to one or two threads. Run in a working copy. The two 18 MB uncompressed-ratio archives are intermediate files and are omitted. Default paths in the scripts correspond to the working directory used in Stage 1.

    python BASE/experiments/primary/generate.py --accuracy 3 --output GRID
    python prepare_ratios.py --base BASE --grid GRID
    python prepare_ratios.py --base BASE --grid GRID --alternate --out alt.npz
    python compact.py
    python certify.py
    python contrast.py --base BASE

The baseline calls the old integrated covariance routine, then uses an independent T/E normalization and sum/difference whitening. The alternative interpolates in linear \(q\), uses a different mesh around zeros and seven-node quadrature across the full CAMB grid. Both retain the old stress samples. The practical upper statement applies to the stored 1,024 coupling intervals subject to the assumptions above.

## Method literature and attribution

- [Neyman & Pearson (1933)](https://doi.org/10.1098/rsta.1933.0009) gives the classical optimality result for simple pairs.
- [Imhof (1961), §3](https://doi.org/10.1093/biomet/48.3-4.419) describes inversion of quadratic-form distributions. This is the previous calculation against which this audit is compared.
- [Carr & Madan (1999)](https://engineering.nyu.edu/sites/default/files/2018-08/CarrMadan2_0.pdf) treats exponential damping for transformed option payoffs. [Lee (2004), §6](https://math.uchicago.edu/~rl/dft.pdf) analyzes Fourier truncation and aliasing.
- [Dong, Roth & Su, Proposition 2.12](https://arxiv.org/abs/1905.02383) discusses the duality of testing trade-offs and privacy parameters. [Zhu, Dong & Wang, Definition 2 and §4.2](https://arxiv.org/abs/2106.08567) connect the positive-part divergence and characteristic functions. [Alghamdi et al. (2023), Theorem 3.1 and Appendix E](https://proceedings.mlr.press/v202/alghamdi23a.html) derive an exponentially tilted transform of the privacy curve. These statistical identities are relevant here without any privacy interpretation of cosmological data.
- [Johansson (2017)](https://arxiv.org/abs/1611.02831) describes the Arb midpoint-radius arithmetic used to evaluate the final inequalities.
- Original transfer data and assumptions derive from [B. Croone, Future Boundary Cosmology v1.0.0](https://doi.org/10.5281/zenodo.25079122), and the separate follow-up numerical package. The present compact bounds and weight tables are new computations, independent of the archived DOI.

