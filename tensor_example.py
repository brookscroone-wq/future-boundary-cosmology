"""Generate the tensor transfer table and figure used in the manuscript.

Run with Python 3, NumPy, SciPy and Matplotlib. No network or data files are
required. All outputs are written next to this script. The transfer is for
free linear tensor modes in a flat perfect-fluid background with constant
positive Lambda. It omits perturbative anisotropic stress.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


HERE = Path(__file__).resolve().parent
OMEGA_R = 9.2e-5
OMEGA_M = 0.315
OMEGA_L = 1.0 - OMEGA_R - OMEGA_M
H0 = 67.4  # km/s/Mpc
C = 299792.458  # km/s
SAMPLE_Q = np.array([0.25, 1.0, 2.0, 5.0, 10.0])


def transfer(q, start=1e-8, stop=1e5, rtol=2e-10, atol=2e-12, omega_m=OMEGA_M):
    """Solve in N=ln(a) for several wavenumbers and return the future limit."""
    q = np.asarray(q)
    omega_lambda = 1.0 - OMEGA_R - omega_m
    x_initial = q * start / np.sqrt(OMEGA_R)
    initial = np.concatenate((1 - x_initial**2 / 6, -(x_initial**2) / 3))

    def evolve(log_a, state):
        a = np.exp(log_a)
        radiation, matter = OMEGA_R / a**4, omega_m / a**3
        expansion_sq = radiation + matter + omega_lambda
        damping = 3 - (4 * radiation + 3 * matter) / (2 * expansion_sq)
        h, velocity = np.split(state, 2)
        acceleration = -damping * velocity - q**2 * h / (a**2 * expansion_sq)
        return np.concatenate((velocity, acceleration))

    sol = solve_ivp(evolve, (np.log(start), np.log(stop)), initial,
                    method="DOP853", rtol=rtol, atol=atol, t_eval=[np.log(stop)])
    if not sol.success:
        raise RuntimeError(sol.message)
    h, velocity = np.split(sol.y[:, -1], 2)
    # In the late de Sitter regime h=A+O(a^-2)+O(a^-3).
    # h + (dh/dln a)/2 cancels the leading a^-2 term.
    return h + velocity / 2


def compact_coordinate_check(q):
    """Independent integration in b=a/(1+a), with a raw finite endpoint."""
    b0, b1 = 3e-9, 1 - 1e-6
    q = np.asarray(q)
    a0 = b0 / (1 - b0)
    x0 = q * a0 / np.sqrt(OMEGA_R)
    dh_db = -x0**2 / (3 * b0 * (1 - b0))
    initial = np.concatenate((1 - x0**2 / 6, dh_db))

    def evolve(b, state):
        z = 1 - b
        speed_sq = OMEGA_R * z**4 + OMEGA_M * b * z**3 + OMEGA_L * b**4
        derivative = (-4 * OMEGA_R * z**3
                      + OMEGA_M * (z**3 - 3 * b * z**2)
                      + 4 * OMEGA_L * b**3)
        h, velocity = np.split(state, 2)
        damping = derivative / (2 * speed_sq) + 2 / (b * z)
        return np.concatenate((velocity, -damping * velocity - q**2 * h / speed_sq))

    sol = solve_ivp(evolve, (b0, b1), initial, method="RK45",
                    rtol=3e-11, atol=5e-13, t_eval=[b1])
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:len(q), -1]


def suppression(tensor_transfer, alpha):
    return 1 / (1 + alpha * tensor_transfer**2)


def make_figure(q, h_final):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.35, 4.55),
                                      sharex=True, layout="constrained")
    top.plot(q, h_final, color="#21566b", linewidth=1.9)
    top.axhline(0, color="#5d6670", linewidth=0.7)
    top.set_ylabel(r"$T_\infty(k)$")
    top.set_ylim(-0.12, 1.08)
    for alpha, color, style in [(1, "#21566b", "-"), (4, "#a24627", "--")]:
        bottom.plot(q, suppression(h_final, alpha), linestyle=style, color=color,
                    linewidth=1.9, label=rf"$\alpha={alpha}$")
    bottom.axhline(1, color="#5d6670", linewidth=0.7, zorder=0)
    bottom.set_xlabel(r"Dimensionless wavenumber $q=kc/H_0$")
    bottom.set_ylabel(r"$P_\star(k)/P_0(k)$")
    bottom.set_ylim(0.13, 1.08)
    bottom.legend(frameon=False, loc="center right")
    bottom.set_xscale("log")
    bottom.set_xlim(q[0], q[-1])
    ticks = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10]
    bottom.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    for axis in (top, bottom):
        axis.grid(axis="y", color="#d9dee0", linewidth=0.45)
    fig.savefig(HERE / "tensor_figure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    q = np.unique(np.r_[np.geomspace(0.05, 12.0, 301), SAMPLE_Q])
    h_final = transfer(q)
    compact = compact_coordinate_check(SAMPLE_Q)
    reference = h_final[np.searchsorted(q, SAMPLE_Q)]
    tighter = transfer(SAMPLE_Q, start=1e-9, stop=1e6,
                       rtol=2e-12, atol=2e-14)
    max_compact = np.max(np.abs(reference - compact))
    max_tighter = np.max(np.abs(reference - tighter))
    zero_error = np.abs(transfer([0.0])[0] - 1)
    if max_compact > 2e-8 or max_tighter > 2e-8 or zero_error > 1e-14:
        raise ArithmeticError("Tensor transfer convergence check failed")
    data = np.column_stack((q, q * H0 / C, h_final,
                            suppression(h_final, 1), suppression(h_final, 4)))
    np.savetxt(HERE / "tensor_transfer.csv", data, delimiter=",", fmt="%.12g",
               header="q,k_Mpc_inv,T_inf,power_ratio_alpha1,power_ratio_alpha4",
               comments="")
    make_figure(q, h_final)
    print("q, k [Mpc^-1], T_inf, power ratio (alpha=1), power ratio (alpha=4)")
    print(data[np.searchsorted(q, SAMPLE_Q)])
    print(f"Max |delta T| independently in b: {max_compact:.3e}")
    print(f"Max |delta T| with tighter N solve: {max_tighter:.3e}")
    print(f"k=0 constant-mode error: {zero_error:.3e}")
