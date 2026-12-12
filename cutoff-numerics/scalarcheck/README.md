# An independent scalar state at quadratic order

The example answers a restricted question. Do normalized mode functions, isotropy, a Hadamard ultraviolet condition and a small free-field energy diagnostic require a nonzero scalar power deficit? They allow a state with no such deficit at linear order. Whether a specified dynamical mechanism selects or prepares this state remains open.

## Reproduction

Use Python 3.12, NumPy and SciPy. Set CORE to the directory containing joint.py, power_bound.py, stress_transfer.csv and refined.npz. Set GRID to the angular_all.npz produced by generate.py. Run these commands from this directory, replacing paths according to the location of the main project. The working directory receives the CSV files.

    export OPENBLAS_NUM_THREADS=1
    python tensor_state.py --core "$CORE" --angular "$GRID"
    python tensor_state.py --core "$CORE" --angular "$GRID" --fine
    python stress_extra.py > stress_extra.csv

The two resolutions change quadrature and knot spacing with the same transferred modes. They test integration accuracy. Regeneration with the same software is distinct from independent validation of the transfer equations.

In state*.csv, D is Kullback–Leibler divergence in nats, power is the size-controlled optimal test probability against the regulated state and base_power is the comparison against the ideal smooth cutoff. D_regularization compares the ideal smooth rival to its regulated version. The last column gives the ratio of regulated to ideal rival B quadrupoles. In stress*.csv, D is instead the dimensionless initial inverse conformal Hubble rate. Absolute stress columns are numerical upper estimates in units of the slow-roll kinetic scale defined below. The reported occupation_max is a sampled maximum. Probability 0.0015 means 0.15%.

## Construction

For a canonical inflaton and two tensor polarizations, eliminating the linear lapse and shift gives a decoupled scalar and tensor quadratic action. Choosing polarization tensors of unit norm, the scalar canonical variable is $v=z\zeta$ with $z=a\sqrt{2\epsilon}M_{\rm Pl}$, and tensor variables are $v_\lambda=aM_{\rm Pl} h_\lambda/2$. Mode frequencies squared are $k^2-z''/z$ and $k^2-a''/a$, respectively. Take the reference scalar state unchanged. Choose a common tensor state on both helicities, with a phase convention in which the reference late growing coefficient is real. The tensor mode becomes

$$
\widetilde u_k=\cosh(s)u_k-\sinh(s)u_k^*,\qquad
s=\frac{W(q)}4\ln[1+(b/q)^6],\qquad q=kc/H_0 .
$$

The Wronskian is preserved, and the growing power is multiplied by $e^{-2s}$. The scalar remains in its reference state. For the primary example take

$$
W=S((q-0.4)/0.1)S((30-q)/6),\qquad
S(x)=[1+\exp(1/x-1/(1-x))]^{-1}
$$

for $0<x<1$, extended as zero below and one above. This smooth compact filter gives the smooth rival exactly on $0.5\le q\le24$. A smooth change supported in a compact annulus away from zero momentum adds a smooth two-point kernel to an infrared-regulated Hadamard reference. This avoids logarithmically divergent low-momentum occupation for the unregulated profile. No claim about global Fock equivalence in infinite spatial volume is necessary. The compact momentum-space filter need not be local in position space.

The exercise prescribes a state on a finite slice, with the phase fixed relative to the growing solution. It supplies no local production mechanism. Nonlinear gravitational couplings, consistency relations involving higher correlators and the backreaction of the changed state on the scalar sector are absent at this order. In particular the exact zero scalar deficit pertains to decoupled quadratic dynamics on a chosen background.

## Stress diagnostics

The normalization uses $\hbar=c=1$, reduced Planck mass, and $H^2/(8\pi^2\epsilon M_{\rm Pl}^2)\simeq A_s=2.1\times10^{-9}$ as a leading slow-roll estimate. The Hubble rate is held constant in the mode functions for this estimate, while $\epsilon$ is the nonzero reference slow-roll value. Define $D=H_0/(a_iH_i)$, $y=-k\tau=k/(aH)$, $n=\sinh^2s$, $m=\sinh s\cosh s$. The common-slice choice $D=5$ puts all excited modes in $2<k/(a_iH_i)<150$. Modes at the lower end are only moderately inside the Hubble radius.

For the two-derivative free scalar analogue of both helicities, use $u=H(1-iy)e^{iy}/\sqrt{2k^3}$. Subtract the reference expectation value. In units of $\epsilon M_{\rm Pl}^2 H^2$, the state-dependent energy and pressure are

$$
\Delta\rho=4 A_s\int y^2\{n(1+2y^2)-m\,\mathrm{Re}[(1-2iy)e^{2iy}]\}\,d\ln q,
$$

$$
\Delta p=\frac{4 A_s}3\int y^2\{n(2y^2-1)-m\,\mathrm{Re}[(4y^2-1+2iy)e^{2iy}]\}\,d\ln q.
$$

Taking absolute values gives positive integrands bounded by substituting $y=qD$ after bounding the pressure polynomials by $1+2y^2$ and $1+4y^2$, because $y$ decreases during the de Sitter part. For an e-fold derivative integrate by parts in $\ln q$ before taking the absolute value, replacing $n,m$ by their logarithmic derivatives. Compact support eliminates boundary terms. The high-frequency particle estimate is $8 A_s D^4\int q^4 n\,d\ln q$. This growth makes the initial time consequential.

For a separate convention check, Eq. (2.22) of Boyanovsky et al. adds the real symmetrized $M_{\rm Pl}^2H\langle\dot h_{ij}h_{ij}\rangle$ term to the two-field energy. With $h_{ij}h_{ij}=4\sum_\lambda \phi_\lambda^2/M_{\rm Pl}^2$, this replaces the energy brace by $n(2y^2-7)-m\,\mathrm{Re}[(-7+6iy)e^{2iy}]$. The script stress_extra.py uses the triangle-inequality bound $n(2y^2+7)+m\sqrt{49+36y^2}$. This energy estimate depends on the gravitational pseudotensor convention.

At $b=3.9865886514554$ and $D=5$, the particle estimate is $3.8671\times10^{-4}$. The free-field bounds on density and pressure are $4.715\times10^{-4}$ and $6.958\times10^{-4}$, rounded up. The additional density convention gives $6.685\times10^{-4}$. Each result is a scale diagnostic. Neither convention solves the interacting semiclassical Einstein equations.

## Sources

* S. Kundu, [Non-Gaussianity Consistency Relations, Initial States and Back-reaction](https://arxiv.org/abs/1311.1575), Eqs. (6.6) and (6.7), illustrates independent Bogoliubov factors and higher-point constraints.
* A. Ashoorioon, [Rescuing Single Field Inflation from the Swampland](https://arxiv.org/abs/1810.04001), discusses distinct tensor and scalar excitations and phase dependence.
* D. Boyanovsky, H. J. de Vega and N. G. Sanchez, [CMB quadrupole suppression I](https://arxiv.org/abs/astro-ph/0607508), Eq. (2.22) and the discussion immediately after Eq. (2.57), distinguishes the tensor pseudotensor from the two-field ultraviolet estimate.
* R. Flauger, D. Green and R. A. Porto, [On Squeezed Limits in Single-Field Inflation I](https://arxiv.org/abs/1303.1430), Eq. (3.19), gives the leading high-frequency single-species energy integral.
