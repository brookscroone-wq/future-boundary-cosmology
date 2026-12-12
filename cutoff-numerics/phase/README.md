# A preinflationary tensor state with exactly the smooth competing spectrum

The terminal model reweights the **regular real solution** of a late dust–vacuum evolution with radiation corrections. The comparison below instead uses a **complex canonical mode** on a hypothetical early dust–vacuum background. No identification of those two epochs, density scales or state prescriptions is required. In particular the comoving transition scale is free.

## 1. An exact quadratic invariant and the Gaussian it selects

Use units with c=1 and denote the early constant Hubble contribution by H_I. Let x=a/a_t with dust and vacuum densities equal at a_t, τ=a_t H_I η, κ=k/(a_t H_I), and q_t=a_t H_I/H₀. Write primes for τ derivatives. Assume the standard quadratic action for two independent Einstein tensor helicities without anisotropic stress. The rescaled canonical mode u=√(a_t H_I) v_k has Wronskian u u*′−u* u′=i. A spatially flat background with H²=H_I²(1+x⁻³) yields

    x′²=x+x⁴,    U=x″/x=1/(2x)+2x²,    u″+(κ²−U)u=0.
    U″=3U²,     U′²=2U³−27/4.

Set B=κ²+U/2 and R=√(κ⁶+27/64). For a real mode and its canonical momentum π, define

    I = ½ [ B π² − (B′/2)(uπ+πu) + (B″/2 + B(κ²−U)) u² ].

This is a quadratic invariant in the sense of Lewis and Riesenfeld [3]. The coefficient of u² in its derivative vanishes because B‴+4(κ²−U)B′−2U′B=0. The determinant of its symmetric quadratic form is

    B²(κ²−U) + B B″/2 − B′²/4 = R² > 0.

B is positive. Thus I has a unique centered normalizable Gaussian ground state per real mode. A higher spatial derivative in this *auxiliary invariant* leaves the ordinary tensor propagation equation unchanged. If one requires the coefficient B to be monic linear in κ², the differential identity above first forces B=κ²+U/2+b and then bU′=0. The polynomial ansatz is a choice. Other positive invariants and other Gaussian states exist.

One convenient initial slice is x=1/2, before acceleration. Here U=3/2 and U′=0, so

    I = ½ [(κ²+3/4)π² + (κ⁴−3κ²/4+9/16)u²].

Both coefficients are positive polynomials in κ². Their position-space operators on the reduced degrees of freedom involve finitely many derivatives. The state may be specified on this single finite slice without knowing future observations or fitting a separate phase for each mode. This does not imply a causal production mechanism, nor that I is the physical tensor energy.

The normalized complex mode of this Gaussian at any x>0 is

    u = √(B/(2R)) exp(−i∫ R/B dτ),       u′/u = B′/(2B) − iR/B.

Its time dependence follows from the exact complex solution of Sasaki and Suzuki [1, Eqs. 4.9–4.11] in equality units. Their solution and classical product technique should be credited explicitly. Their formula gives y=4B/x² and the constant in their phase becomes 8R. The late ratio to the dimensionless de Sitter primordial power with asymptotic H_I is

    g = lim[x→∞] 2κ³ |u/x|² = κ³/R
      = [1 + (q_c/q)⁶]⁻¹ᐟ²,       q_c=(√3/2) q_t.

The formula is exact for this state and background. It is independent of the heuristic phase average used to motivate the cutoff in the earlier research note. The smooth spectrum is not equal mode by mode to the oscillatory terminal filter.

More generally U″=3U²+c and U′²=2U³+2cU+d give R²=κ⁶+cκ²/4−d/16 by substitution. For radiation plus constant potential, x′²=1+x⁴, U=2x², c=4 and d=0. This produces [1+(q_t/q)⁴]⁻¹ᐟ², as in the flat, massless scalar calculation of Sasaki and Suzuki [2, Eq. 3.37]. The same equation holds for a free tensor helicity. In both cases positivity and the late de Sitter asymptote are needed. An arbitrary mixture of radiation, dust and vacuum need not satisfy the identity.

## 2. What this buys and what still fails

**No singular initialization.** As x→0 the dust mode u/x grows as x⁻³ᐟ². The proposed state is specified on a finite slice, e.g. x=1/2. Extrapolating it to arbitrarily large curvature is unjustified. The independent integration in branches.py starts from x=0.05, 0.25 and 1 for nine κ values on each background, evolves h=u/x to log x=18 and compares complex endpoints with a separate phase quadrature. Across 54 cases the largest relative error in power is 5.39×10⁻¹² and the Wronskian error is below 4×10⁻¹⁶.

**No subhorizon argument for the largest modes.** The minimum of aH/H₀ is √3 · 2⁻¹ᐟ³ q_t at x=2⁻¹ᐟ³. For the benchmark fit q_t=3.42772 this is 4.71219. Modes with q below 4.71 have no subhorizon era in this stage. The ultraviolet plane-wave limit supplies no unique vacuum for them. A winding phase constraint based on a single deep-subhorizon preparation time in an approximately de Sitter geometry does not apply. The mathematical lower bound for that other phase ansatz is unaffected [10].

**Ultraviolet check.** On compact intervals inside x>0, W=R/B=κ−U/(2κ)+O(κ⁻³) has a full large-κ symbol expansion, including time derivatives. It solves W²=κ²−U−W″/(2W)+3(W′/W)²/4 exactly. In the scalar analogue, the high-momentum two-point kernel has phase K·(y−y′)−|K|(τ−τ′) and amplitude proportional to exp[−i∫(W−κ)dτ]/[2√(W(τ)W(τ′))], a symbol of order −1 with κ=|K|. Here y is the comoving coordinate in the same units. Its singularities therefore lie in the positive-frequency null relation. The low-κ integral is smooth on the same patches. With the canonical commutator this gives the usual microlocal argument for a Hadamard two-point function [4,5]. This argument concerns the two free scalar analogues. A treatment of the full constrained gravitational observable and absolute renormalized stress needs independent review.

**No automatic scalar completion.** A canonical scalar can mimic this expansion with φ−φ₀=(2M_Pl/√3) asinh(x⁻³ᐟ²) and V=3M_Pl²H_I²[1+½sinh²(√3(φ−φ₀)/(2M_Pl))]. The background has ε_H=3/[2(1+x³)], and the single-field scalar pump z=a√(2ε_H)M_Pl decays as x⁻¹ᐟ² at late times. Hence z″/z approaches −1/[4(τ_f−τ)²] at leading order. The index of the scalar mode equation approaches zero, very different from the near-scale-invariant value 3/2. The exact background also has no exit from inflation. It fails as a complete single-field model. A massless spectator with the same state inherits the cutoff. A joint model has to justify the scalar spectrum, exit, matching to the hot era, reheating and the absence of unwanted cross-correlations. The T/E/B bound of the main study assumes a common scalar law. This tensor construction alone does not furnish that law.

## 3. Varying the state while retaining the same expansion

For a transparent alternative use Olbermann's time-smeared energy prescription [6–9]. Treat each tensor helicity as a canonical massless scalar analogue. Put N=ln x and choose a smooth time window f=exp[−1/(1−s²)] inside |s|<1 and zero elsewhere. The coordinate s maps the logarithmic window endpoints to −1 and +1 linearly. Weight the physical density by f² in cosmic time. Set H_c=x′/x, D=u′−H_c u and choose the phase of u so that its late growing coefficient is real. For the real and imaginary components i,j define

    E_ij = ∫ f² [D_i D_j + κ² u_i u_j] dN/(x³ H_c).

The normalized Bogoliubov transform minimizing this positive quadratic functional yields g_low = g E_22/√det E. Equivalently, set c₁=tr E and c₂=E₁₁−E₂₂+2iE₁₂. Then tanh(2r_s)=|c₂|/c₁, and v=cosh(r_s)u−exp(i arg c₂)sinh(r_s)u*. This is a different state prescription from minimizing I. The window specifies the interval used to define the state and has no observational interpretation as a detector.

At α=17,011.223 the following entries use the refined primary B calculation, ℓ=2–200. All amplitudes and transfer conventions agree between target and competitor. Power uses the optimal simple pair at false-positive probability 0.1349898%. The fixed column evaluates competitors at the same dust scale q_t=3.42772, even for the distinct radiation control. The fitted column varies only q_t by KL minimization with the window fixed.

| State or x window | Fixed q_t power | Trial q_t | Fitted KL, nats | Fitted pair power |
| --- | ---: | ---: | ---: | ---: |
| Dust invariant | 0.14293% | 3.42772 | 0.00012570 | 0.14293% |
| Radiation invariant | 0.81673% | 3.26840 | 0.10385 | 0.53114% |
| Dust low energy 0.05–0.2 | ≈100% | near lower search edge | 4.60246 | 50.05% |
| Dust low energy 0.25–1 | ≈100% | near lower search edge | 4.59979 | 50.01% |
| Dust low energy 0.5–2 | 4.8216% | 4.08628 | 0.21548 | 0.87425% |
| Dust low energy 1–4 | 83.70% | 2.05980 | 0.05902 | 0.36981% |

The flat reference gives KL 4.59974 nats on this grid. Both earliest windows gave trial fits slightly worse than flat and should be compared with the flat limiting case as well. The search uses 67 logarithmic scale choices from 0.07 to 60, a local scalar search on compressed weights, and then full-grid refinement extending ±0.2% around the trial. These witnesses are not proofs of global optimality. Pair powers quantify ability to reject the chosen rival when the terminal spectrum is true. Quoting a fitted simple-pair power as a discovery probability would be incorrect.

The massless low-energy prescription in a compact window typically drives a q² long-wave tail, whereas the exact dust branch here gives q³. At fixed transition the initial-state choice matters enormously. The comparison does not say that all physically possible states imitate the boundary. Even one admitted competing state suffices to invalidate a universal attribution claim.

## 4. Energy diagnostics

The tabulated bare energy on a finite band uses two massless test helicities, H_I²/M_Pl²=π²rA_s/2, r=0.01, A_s=2.1×10⁻⁹. The ratio to 3M_Pl²H² equals

    r A_s / [12 x⁴(1+x⁻³)] ∫ κ³ (|D|²+κ²|u|²) d ln κ.

At x=0.1 the q=0.01 to 20 band gives 7.58×10⁻⁹. This includes zero-point terms and depends on the band. The auxiliary field formula does not define observable superhorizon gravitational-wave energy.

A cleaner comparison uses the state-dependent difference with the smeared minimum on precisely the same geometry. The excess in a real wavenumber block is tr E−2√det E, evaluated stably as |c₂|²/[c₁+√(c₁²−|c₂|²)]. The ratio to the identically smeared background is

    (r A_s/12) ∫ κ³ [tr E−2√det E] d ln κ / ∫ f² √(1+x⁻³) dN.

Common geometric counterterms cancel. Smooth compact smearing and the large-κ mode expansion give superalgebraic decay of c₂ by repeated integration by parts in its nonstationary phase. Integrating 10⁻⁴≤κ≤400 gives 6.37×10⁻⁹, 4.49×10⁻¹¹, 6.21×10⁻¹² and 2.25×10⁻¹² in the four windows listed above, respectively. The table includes smaller upper cutoffs and doubled time and wavenumber resolutions. This supports the more modest claim of small relative energy cost for the two test fields. It does not determine the absolute renormalized energy, the stress at all times, or gravitational consistency.

## 5. Reproduce

Use Python 3.12 with NumPy 2.3.5 and SciPy 1.17.0. Supply the baseline angular_final.npz or refined angular_extra.npz files and the original sky/stress_transfer.csv. The two grids can be generated with the companion code [11], using CAMB 1.6.6. Set the path to its sky folder in SKY below. The regenerated angular files are cached intermediates. Run from this directory.

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=2
    python "$SKY/generate_sky.py" --accuracy 3 --lens --output angular_final.npz
    python "$SKY/generate_sky.py" --accuracy 4 --output angular_extra.npz
    python branches.py --angular angular_final.npz --terminal "$SKY/stress_transfer.csv"
    python branches.py --angular angular_extra.npz --terminal "$SKY/stress_transfer.csv" --fine
    python energy_gap.py

The signed terminal response is interpolated before squaring. Integration uses 4 or 6 Gauss nodes per log-wavenumber interval over the full angular grid including added nodes near terminal zeros. The target weight above q=100 is unity. The alternative extends to the full grid. Adaptive characteristic-function inversion computes the simple-pair power. The two runs use 75,168 and 191,448 integration nodes and refine the low-energy state interpolation separately. At κ above about 81 or 121, respectively, the low-energy correction is set to zero for numerical integration. The largest correction in the final 100 interpolation nodes across all four windows is about 1.1×10⁻⁴ in the standard run and 1.1×10⁻⁵ in the finer run. The near-flat cases depend on the search edge. No data were fitted. Use the CSV files for exact scales, diagnostics and comparisons.

## 6. Evidence map and novelty boundary

1. T. Sasaki and H. Suzuki, [Exact solutions of primordial gravitational waves](https://arxiv.org/abs/1806.08052), Eqs. 4.9–4.11. Source of the exact dust and cosmological constant complex mode. Their application is gravitational-wave propagation.
2. T. Sasaki and H. Suzuki, [Tracking Pre-inflation Era from density perturbation spectra](https://arxiv.org/abs/1810.06783), Eqs. 3.31–3.37. Direct precedent for quantizing the radiation/curvature case and obtaining a smooth primordial cutoff. See also T. Sasaki's [Hokkaido thesis](https://eprints.lib.hokudai.ac.jp/dspace/bitstream/2115/78435/1/Tadashi_SASAKI.pdf), especially the contrast between propagation in the first part and preinflation in the second.
3. H. R. Lewis Jr. and W. B. Riesenfeld, [An Exact Quantum Theory of the Time-Dependent Harmonic Oscillator and of a Charged Particle in a Time-Dependent Electromagnetic Field](https://doi.org/10.1063/1.1664991) (1969). Quantum invariants provide the general method.
4. M. J. Radzikowski, [Micro-local approach to the Hadamard condition in quantum field theory on curved space-time](https://doi.org/10.1007/BF02100096) (1996). Wavefront criterion for the scalar field.
5. W. Junker and E. Schrohe, [Adiabatic vacuum states on general spacetime manifolds](https://arxiv.org/abs/math-ph/0109010), Sec. 6. Adiabatic order and its relation to the microlocal criterion.
6. H. Olbermann, [States of Low Energy on Robertson-Walker Spacetimes](https://arxiv.org/abs/0704.2986), Sec. 3. Minimization of a temporal average.
7. R. Banerjee and M. Niedermaier, [Bonus Properties of States of Low Energy](https://arxiv.org/abs/2006.08685), especially Theorems 2.1 and 4.2 and Secs. 3–5. Massless infrared behavior and the Gelfand–Dickey identities.
8. R. Banerjee and M. Niedermaier, [States of Low Energy on Bianchi I spacetimes](https://arxiv.org/abs/2305.11388), Sec. 3. Hadamard proof in a broader class.
9. M. Martín-Benito, R. B. Neves and J. Olmedo, [Non-oscillatory power spectrum from States of Low Energy in kinetically dominated early universes](https://arxiv.org/abs/2104.14850), Secs. III–IV. Different preinflationary backgrounds and dependence on the window.
10. D. Boyanovsky, H. J. de Vega and N. G. Sanchez, [CMB quadrupole suppression I](https://arxiv.org/abs/astro-ph/0607508), especially Sec. V on the phase of a localized transient.
11. B. Croone, [Future Boundary Cosmology, v1.0.0](https://doi.org/10.5281/zenodo.25079122). Original terminal solver and angular inputs. Code MIT and generated outputs CC BY 4.0. This analysis adds independent projections and new trial states.
12. S. Bahrami and É. É. Flanagan, [Sensitivity of inflationary predictions to pre-inflationary phases](https://arxiv.org/abs/1505.00745), Sec. 7.1 and Fig. 7. Actual coupled radiation/inflaton background and tensor spectra.
13. P. R. Anderson et al., [Semiclassical predictions regarding a pre-inflationary era and its effects on the power spectrum](https://arxiv.org/abs/2005.12370), Eqs. 42–46 and Sec. V. Limitations of assuming adiabatic initial data on long wavelengths.
14. Y. A. Ageeva and M. A. Stepanov, [Cosmological spectroscopy](https://arxiv.org/abs/2612.00124), Sec. 2 and later scattering results. Related integrable-systems viewpoint. Their stationary asymptotic scattering problem differs from a frozen growing amplitude in an inflating universe.

The possible contribution to investigate is the relation between the two dust branches, the finite-slice invariant prescription and the power ceiling for their projected comparison. Prior art already covers the exact mode functions, quantum invariants, preinflationary infrared suppression and state minimization. No priority claim is supported.
