"""Independent long-wave, distance and background-parameter sensitivity checks.

Run python background_checks.py > background_checks.json in the source directory.
The individual parameter variations do not sample a joint Planck posterior.
"""
import json
from math import sqrt
from scipy.integrate import quad
from tensor_example import H0, C, OMEGA_L, OMEGA_M, OMEGA_R, transfer, suppression


def background_polynomial(a):
    return OMEGA_R + OMEGA_M * a + OMEGA_L * a**4


def inverse_expansion(a):
    return a**2 / sqrt(background_polynomial(a))


def coefficient_integrand(a):
    inner = quad(inverse_expansion, 0, a, epsabs=1e-10, epsrel=1e-11)[0]
    return inner * inverse_expansion(a) / a**4


def main():
    coefficient = sum(quad(coefficient_integrand, lo, hi, epsabs=1e-10,
                           epsrel=1e-10)[0] for lo, hi in [(0, 1), (1, float("inf"))])
    q = 0.002
    estimate = float((1 - transfer([q])[0]) / q**2)
    if abs(estimate - coefficient) > 1e-5:
        raise ArithmeticError("Finite-wavelength coefficient disagrees with its long-wave limit")
    distance = quad(lambda a: 1 / sqrt(background_polynomial(a)), 1 / 1091, 1)[0]
    rows = []
    for hubble, matter in [(H0, OMEGA_M), (H0 - 0.5, OMEGA_M), (H0 + 0.5, OMEGA_M),
                           (H0, OMEGA_M - 0.007), (H0, OMEGA_M + 0.007)]:
        amplitude = transfer([H0 / hubble], omega_m=matter)[0]
        rows.append({"H0": hubble, "Omega_m": matter,
                     "suppression_percent_alpha1": float(100 * (1 - suppression(amplitude, 1)))})
    print(json.dumps({"low_q_coefficient": coefficient, "q_check": q,
                      "coefficient_at_q_check": estimate, "chi_star_H0_over_c": distance,
                      "fixed_k_Mpc_inv": H0 / C, "one_at_a_time_variations": rows}, indent=2))


if __name__ == "__main__":
    main()
