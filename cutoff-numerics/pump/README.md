# Reconstruction of an unmodified scalar spectrum and a suppressed tensor spectrum

This is a conditional counterexample at quadratic order. It uses a prescribed tensor state and a freely specified coefficient in the effective theory of inflation. It gives a finite interval with positive kinetic terms, a power-law scalar pump and the dust–vacuum tensor pump on the same homogeneous trajectory. It makes no claim of a microscopic formation mechanism, uniqueness, weak coupling through all scales, or an observed preference for this model.

## Reproduce

Run from this folder using Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Each run produces a JSON summary, a per-mode CSV, and a CSV of the background before imposing the tensor-speed return. The file names begin with the supplied tag. Use a new output directory to preserve the reference files.

    python reconstruction.py --folder check
    python reconstruction.py --tol 2e-12 --tag fine --folder check
    python validate.py

The last command checks the archived output, independently verifies selected background identities by finite differences and propagates one test mode. The optional --b flag changes the dimensionless cutoff scale. The shooting bracket, verification tolerances and finite interval are designed for the reported benchmark.

## Model

Set the speed of light to unity. Use reduced Planck mass M. Define the dimensionless wavenumber q = k/H₀, sound-time scale K = a_t H_I, q_t = K/H₀ = 2b/√3, κ = k/K, Q = k_*/K, s = a/a_t = exp N, h = H/H_I. The numerical conversion for k in inverse megaparsecs is q = 299792.458 k / 67.4. Both a_t and H_I are normalization constants. They do not denote dust–vacuum equality and a separate vacuum energy in the physical expansion. The numerical benchmark sets H_I equal to H at s = 0.45.

The standard single-clock action is augmented by

    M²/2 ∫√(−g) (c_T⁻² − 1) [δKⁱⱼ δKʲᵢ − (δKⁱᵢ)²] d⁴x.

Here δK is the perturbation of extrinsic curvature on constant-clock hypersurfaces. The term vanishes on the background. Solving the scalar constraint equations leaves the usual curvature action at quadratic order. The scalar shift terms in the displayed combination integrate to a spatial boundary term at that order. The tensor action has the positive kinetic coefficient M² a²/(8 c_T²) and gradient coefficient M² a²/8 in conformal time. This choice of frame has scalar sound speed one. A change of frame that sets c_T to one transforms the background and scalar action as well [1,2].

### Scalar reconstruction

Use ν = (4 − n_s)/2, p = ν − 1/2, F = 2^(2ν−3) [Γ(ν)/Γ(3/2)]², E = r F/16 and H_I²/M² = π² r A_s/2. Numerical inputs are n_s = 0.965, r = 0.01, A_s = 2.1×10⁻⁹ and k_* = 0.05 Mpc⁻¹. Here r is the tensor normalization before applying the cutoff.

Let y = −ln(−k_* η), w = −aHη in physical conformal time η. Prescribe the curvature pump z_s = a√(2ε) M = a_t Q√(2E) M exp(p y). Then

    ε = E (s/Q)^(2p−2) (h/w)^(2p)
    d ln h/dN = −ε
    dw/dN = (1−ε)w − 1
    ε₂ = d ln ε/dN = 2(p/w − 1).

The choice fixes z_s''/z_s = (ν² − 1/4)/η². With the positive-frequency Hankel solution v_k = exp(i phase)√(−πη) H_ν^(1)(−kη)/2, the extrapolated constant growing-mode power is F H_I² (k/k_*)^(3−2ν)/(8π² E M²). Fixing the scalar pump as an inverse problem has precedents [3–5]. A canonical background may be represented by dφ/dN = √(2ε) M and V = M² H² (3−ε).

The integration starts in reverse at N_f = 58 with (1−ε_f)w_f = 1, choosing h_f to reach h_i = 1 at N_i = ln(0.45). This endpoint determines the offset of conformal time for the constructed scalar pump. It does not enforce a future cosmological weight on this comparison model.

Existence can be checked analytically. Write t = N_f − N, m = 2p − 2 and D = E(s/Q)^m. The equation for w_f is w_f − D_f h_f^(2p) w_f^(1−2p) = 1, strictly increasing in w_f for positive w_f. With w_f ≥ 1, the backward flow w_t = 1 − w + εw keeps w ≥ 1. Since d(h^(−2p))/dt = −2p D w^(−2p), the maximum decrement on the interval is J = 2p E [(exp(N_f)/Q)^m − (s_i/Q)^m]/m = 0.21624 to five decimals rounded up. Thus h_f = 0.6 yields h_i below 0.624 while h_f = 1 gives h_i above one. Continuous dependence gives a regular solution between them. On this trajectory ε ≤ D_f < 0.00427 and w ≤ 1/(1−D_f) < 1.00429. The finite-interval scalar trajectory extends to smaller N for evaluating initial Hankel data.

The scalar check evolves ζ_NN + (3 − ε + ε₂) ζ_N + [κ/(s h)]² ζ = 0 from −kη = 80 to N = 24, using the exact ratio ζ/ζ_f = iπ(−kη)^ν H_ν^(1)(−kη)/[2^ν Γ(ν)]. Different modes start at different times for numerical convenience only. Equivalently evaluate the same Hankel mode and derivative on a common initial hypersurface. The exact spectral amplitude follows from the canonical normalization. The numerical integration verifies propagation of that branch.

### Tensor reconstruction

Use the dimensionless sound time u = K ∫c_T dη. In this coordinate the tensor pump is a/√c_T. Set it equal to a_t x with (dx/du)² = x + x⁴. This condition depends on the expansion through

    ds/dx = h(s) x² / √(x+x⁴),     c_T = (s/x)².

At x_i = 0.5, s_i = 0.45 we have c_T = 0.81. The inverse is monotone. Since h ≤ 1, ds/dx ≤ 1, preserving s < x and a positive subluminal tensor speed until the smooth return to unity. Before this return the tensor-frame variables ã = a/√c_T and dṫ = √c_T dt have Hubble parameter H_I√(1+x⁻³). The physical frame has slow roll and no required early dust fluid.

In sound time write U = x_uu/x = 1/(2x) + 2x², B = κ² + U/2, R = √(κ⁶+27/64). The normalized complex mode √(B/(2R)) exp(−i∫ R/B du) uses the exact solution of [6]. Its Wronskian is i in u. Since B_u = 0 at x_i, one can initialize the tensor mode divided by its asymptotic modulus as Z = √B/x, Z_N = [−d ln x/dN − i(R/B)c_T/(s h)] Z there. This is the invariant ground state prescribed in the manuscript. It gives tensor power 2 H_I² κ³/(π² M² R), summed over both helicities, in the asymptotic freeze-out limit. Other prescriptions need not give this spectrum.

The numerical check evolves the tensor equation in the original physical e-fold variable,

    Z_NN + (3 − ε − 2 d ln c_T/dN) Z_N + [κ c_T/(s h)]² Z = 0.

At ln x equal to 8, 12 or 16 the code interpolates ln c_T to zero over a duration of one or three e-folds. If t denotes the fraction of that duration elapsed, the fraction of the original ln c_T retained is 1 − L(t)/[L(t)+L(1−t)] with L(t) = exp(−1/t) for t > 0 and zero otherwise. This smooth interpolation is followed by eight e-folds with c_T = 1. Since the modes are outside their horizons, this is a freeze-out test. An adiabatic short-wave argument for these modes would be inappropriate. No model of reheating or ultraviolet state preparation is assumed.

## Results and limits

The 41 modes span 0.001 ≤ q ≤ 510 for b = 3.9865886514554. The finer integration gives these maximum absolute fractional errors from the late analytic power.

| ln x at start | 1 e-fold | 3 e-folds |
|---|---:|---:|
| 8 | 1.22×10⁻⁵ | 2.64×10⁻⁶ |
| 12 | 6.32×10⁻⁹ | 1.34×10⁻⁹ |
| 16 | 8.60×10⁻¹² | 1.05×10⁻¹¹ |

Values are rounded up. The scalar maximum is below 7.15×10⁻¹². The CSV field error is final power divided by extrapolated growing-mode power minus one. The d_abs field is the magnitude of the e-fold derivative of the normalized mode at the last numerical time. At ln x = 16 the residual is near the numerical tolerance floor. The two integration tolerances show which digits are meaningful.

The background has H_*/H_I ≈ 0.99725 at k_* = aH. The unreturned tensor speed is between about 0.5155 and 0.99095. The initial absolute logarithmic speed derivative is 3.4 per e-fold. The calculation uses the full tensor equation. The speed variation need not be slow. At q = 510 the physical wavenumber at the initial tensor slice is about 246 H_I. No statement of control up to this energy follows from positive quadratic coefficients. The unknown interaction cutoff, non-Gaussianity, radiative stability, renormalized stress, and common physical preparation of the two states are separate questions. The ideal angular comparison in the paper uses the analytic spectra. The numerical demonstration checks a finite interval of scales and cannot certify all wavelengths.

## References

1. P. Creminelli, J. Gleyzes, J. Noreña and F. Vernizzi, [Phys. Rev. Lett. 113, 231301 (2014)](https://doi.org/10.1103/PhysRevLett.113.231301), Eqs. (1), (5) and argument before Eq. (11).
2. Y. Cai, Y.-T. Wang and Y.-S. Piao, [Phys. Rev. D 94, 043002 (2016)](https://doi.org/10.1103/PhysRevD.94.043002), Eqs. (1)–(3) and Appendix A.
3. A. A. Starobinsky, [Inflaton field potential producing the exactly flat spectrum of adiabatic perturbations](https://arxiv.org/abs/astro-ph/0507193).
4. A. Gallego Cadavid and A. E. Romano, [One spectrum to rule them all?](https://arxiv.org/abs/1712.00089).
5. A. Gallego Cadavid, A. E. Romano and A. R. Liddle, [Phys. Rev. D 106, 083512 (2022)](https://doi.org/10.1103/PhysRevD.106.083512).
6. T. Sasaki and H. Suzuki, [PTEP 2018, 113E03](https://doi.org/10.1093/ptep/pty115), Eqs. (4.9)–(4.11).

For a uniform bound through the end of the constructed epoch and its effect on the primary angular comparison, see [UNIFORM.md](UNIFORM.md) and run `python uniform_exit.py`.
