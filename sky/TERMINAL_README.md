# Terminal tensor transfer with free-streaming radiation

The primary endpoint grid is a dimensionless signed amplitude to be squared inside the boundary suppression. The expansion parameters match the CAMB model in the sky calculation: flat geometry, H0=67.4 km/s/Mpc, Omega_m=0.315, T_CMB=2.7255 K, N_eff=3.044, zero neutrino masses. The derived radiation density is 9.20713e-5.

For each collisionless species define M(mu)=the integral of dh times exp[i k mu (eta-eta')]. In N=ln(a), dM/dN = h_N + i mu q/(aE) M. The real quadrature of (1-mu^2)^2 M/16 over -1<mu<1 gives the convolution of h' with j2(x)/x^2 in Weinberg's equation (18), arXiv:astro-ph/0306304. The forcing of the metric is -24 times this convolution times the species' fractional contribution to total energy density in N coordinates. Parity permits quadrature over positive mu. The code combines the species-weighted M variables since their free propagation laws agree. For photons the moment starts from zero at the sudden-decoupling epoch z=1090. This approximation neglects their earlier finite mean free path, extended recombination, and all subsequent photon scattering, including reionization, in the endpoint. CAMB includes recombination and reionization for the photon transfer observed on the sky.

The finite regular radiation solution is h=1-x^2/(6+8 f_nu/5)+O(x^4). The source integral starts at early, superhorizon time. Integration in N uses fourth-order Runge–Kutta under both background and phase step controls; double resolution and tighter independent angular quadrature are tested. The final value h+h_N/2 at N=12 removes the leading finite-a drift. q=0 is treated by its constant solution.

From this directory, run with Python 3, SciPy, NumPy, g++ with OpenMP and (only for photon_opacity_check.py) CAMB 1.6.6.

    OMP_NUM_THREADS=4 python terminal_stress.py --output stress_transfer.csv
    OMP_NUM_THREADS=4 python terminal_stress.py --photon-decoupling -1090 --output stress_neutrino_only.csv
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python validate_stress.py > stress_checks.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python photon_opacity_check.py > photon_checks.json

The last optional cross-check computes photon Thomson intensity/polarization using CAMB's standard recombination and reionization opacity, continuing today's free electron fraction after a=1. It solves the angular tensor equations in Baskaran, Grishchuk & Polnarev, Phys. Rev. D 74, 083008 (2006), equations (50)–(53). Photon anisotropic stress is the intensity quadrupole, proportional to the (1-mu^2)^2 integral of xi-beta; the collisionless limit reproduces the same Weinberg kernel. The full calculation begins at z=2500 after an earlier first-order tight-coupling approximation; changing the starting redshift is a separate check. This computation checks selected wavenumbers. The archived dense angular-projection grid uses the sudden-decoupling treatment.
