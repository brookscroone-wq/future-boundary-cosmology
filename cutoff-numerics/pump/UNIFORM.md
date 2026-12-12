# A uniform bound on the finite return of the tensor speed

The calculation below strengthens the sampled mode check. It concerns linear evolution up to the end of the constructed interval, evaluated at the same time for all modes. It does not evolve through reheating. It assumes the same subsequent transfer operator in the two angular spectra. Run `python uniform_exit.py` for the numerical constants. They are evaluated with slack in ordinary double precision.

## Control of the background

Use the conventions and existence argument in README.md. Let the unreturned tensor speed be c₀ = (s/x)², where x continues to solve the prescribed dust–vacuum equation even when it serves only as a comparison. Let the physical tensor speed c₁ agree with c₀ until x reaches X = exp(12) at N_R. It then obeys c₀ ≤ c₁ ≤ 1. The log-speed interpolation in the script is one such choice. For the estimates set t = N − N_R, A = 0.991, d = 0.00427, L = 111 and m = 2p − 2. All tensor modes with 0 < q ≤ 510 obey κ ≤ L at this trial b.

The reconstructed solution has d ln h/dN = −ε with ε ≤ E(s/Q)^m ≤ d. Before the return, s ≤ x. Hence

    h_R ≥ exp(−E [(X/Q)^m − (s_i/Q)^m] / m) > 0.991246.

For x ≥ X, integrate ds/dx = h(s)/√(1+x⁻³). Dropping the positive integral between x_i and 1, bounding h below by its present value and using 1/√(1+v) ≥ 1−v/2 gives

    s ≥ s_i + h(x−1.25) ≥ hx−0.8.

Since h ≥ 0.6, we have s/x ≥ h(1 − 0.8/(0.6X)) ≥ A exp(−dt). It follows that s ≥ A X exp(t), h ≥ A exp(−dt) and

    0 ≤ c₁²/c₀² − 1 ≤ A⁻⁴ exp(4dt) − 1.

These estimates on s and h refer to the physical background, which is the same for both choices of tensor speed.

## Tensor equation in momentum form

Normalize the unreturned complex metric mode G₀ to have unit limiting modulus. Its exact solution is

    G₀ = √(1 + κ²/x² + 1/(4x³)) exp(−i ∫ R/B du).

Here B = x² + κ² + 1/(4x), R = √(κ⁶ + 27/64) and u is unreturned tensor sound time. Since x ≥ X, |G₀| ≤ 1.000001. Use d ln x/dN ≤ (1+1/(2X³))/h and du/dN = c₀/(sh) ≤ 1/(xh). The derivative has the bound

    |G₀,N| ≤ (1+1/(2X³))[κ²/x² + 3/(8x³)]/h + 1.000001 R/(x³h)
            ≤ 4.8×10⁻⁷ exp[−(2−d)t].

The returned mode G₁ has identical metric data and momentum before the speed changes. For j = 0,1 the equation is

    (Pⱼ Gⱼ,N)_,N + D Gⱼ = 0,       Pⱼ = s³h/cⱼ²,       D = κ²s/h.

Let Δ = G₁ − G₀. Integrate the difference of these two equations to obtain

    Δ_N = (c₁²/c₀²−1)G₀,N − (1/P₁)∫₀ᵗ D(v)Δ(v) dv.

For M = sup |Δ| on the finite return interval through N_f = 58, a second integration bounds the first term using the exponentials above. The magnitude of the second term is bounded by

    M κ²/(s_R²h_R²) ∫₀^∞ exp[−(3−d)t] ∫₀ᵗ exp[(1+d)v] dv dt.

Only the bounding integrals extend to infinity. No assumed inflationary stage is extrapolated beyond N_f in this estimate. Thus

    M ≤ 4.8×10⁻⁷ [ A⁻⁴/(2−5d) − 1/(2−d) ] + L² M/[ A⁴ X² (3−d) (2−2d) ].

The coefficient of M on the right is below 8.1×10⁻⁸ and M < 1.11×10⁻⁸. At N_f the fractional discrepancy of unreturned power from unity is at most L² exp(−2N_f) + exp(−3N_f)/4 < 10⁻⁴⁵. The returned power therefore differs from unity by less than 2.3×10⁻⁸ uniformly on the stated tensor range. No derivative of the speed after N_R appears in this estimate. It applies to the linear action even if the return is rapid. It supplies no control on interactions during such a return.

## Scalar finite-time residual

For 0 < q ≤ 512 the Hankel argument z = −kη at N_f is at most 112/[0.6 exp(N_f)(1−d)] < 1.22×10⁻²³. For the scalar mode divided by its frozen limit write iπ(z/2)^ν H_ν^(1)(z)/Γ(ν) in terms of J_{−ν} and J_ν. The leading term is one. The J_{−ν} residual is bounded by exp[z²/(4 min(ν−1,2−ν))]−1 using the absolute series at 1 < ν < 2. The J_ν contribution is bounded by π(z/2)^(2ν) exp(z²/4)/[|sin(πν)|Γ(ν)Γ(1+ν)]. Together they give a fractional power error below 10⁻⁴⁴. This analytic small-argument estimate is distinct from numerical integration error.

## Implication for the refined comparison

Take the refined CAMB experiment and its fixed trial scale b = 3.9865886514554. The transfer grids used for tensors and scalars are contained within the respective ranges above. Consider only covariance integrals with common positive transfer weights and identical transfer functions, including the same reference calibration factors. Multiplication by spectra differing fractionally by at most e = 2.3×10⁻⁸ gives full covariance ratios in [1−e, 1+e] by positive semidefinite order. For D_obs = 3(201²−4) = 121191 real primary sky coordinates, the Gaussian divergence between the finite and ideal rivals is bounded by D_obs e²/[4(1−e)], using x−ln(1+x) ≤ x²/[2(1−e)] for |x| ≤ e. Pinsker's inequality bounds total variation by 2.9×10⁻⁶.

Let p₀ = Φ(−3), v denote that total variation bound, and π₀ the power ceiling from the specified ideal rival. For any test with rejection probability at most p₀ under the finite rival, its probability under the ideal rival is at most p₀+v. Randomly keeping each rejection with probability p₀/(p₀+v) gives a test for which the ideal ceiling applies. Therefore the original test has power at most π₀(1+v/p₀). The refined numerical pair ceiling 0.00147713, rounded upward, becomes less than 0.001481. This last inference is conditional on the supplied primary angular quadrature and the numerical pair-power calculation. It concerns one fixed rival at the reference coupling, not all initial spectra or all experiments.
