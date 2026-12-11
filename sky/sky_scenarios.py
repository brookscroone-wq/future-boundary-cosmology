"""Forecast the effect of scalar lensing and tensor amplitude at fixed null amplitude.

The Gaussian lensing approximation omits lensing-induced mode correlations.
Run this script next to project_sky.py and sky_power.py. Results are theoretical.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq
from project_sky import Projection, kl
from sky_power import operating_power


def run(angular, endpoint, output, cutoff=100, order=4, max_step=.12):
    projected = Projection(angular, endpoint, cutoff=cutoff, order=order, max_step=max_step)
    use = projected.ell <= 200
    ell = projected.ell[use]
    if not np.any(projected.lens):
        raise ValueError("Angular input needs the scalar lensing spectrum.")
    if not np.all(projected.lens[use] > 0):
        raise ValueError("Scalar lensing spectrum must be positive on selected multipoles.")
    with Path(output).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["r", "lensing_fraction", "D_at_1e8", "alpha_D4p5", "alpha_power50", "power_at_1e8"])
        for r, fraction in [(0.01, 0.), (0.01, 1.), (0.001, 1.), (0.0001, 1.)]:
            s = projected.bb[use] * (r / .01)
            lens = fraction * projected.lens[use]
            def ratios(alpha):
                return (s * projected.ratios(alpha)[use] + lens) / (s + lens)
            def divergence(alpha):
                return kl(ratios(alpha), ell)
            def power(alpha):
                return operating_power(ell, ratios(alpha)).power
            def crossing(fn, target):
                if fn(1e8) < target:
                    return None
                return 10.**brentq(lambda x: fn(10.**x) - target, 0., 8., xtol=2e-7)
            writer.writerow([r, fraction, divergence(1e8), crossing(divergence,4.5), crossing(power,.5), power(1e8)])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--angular", default="angular_transfer.npz")
    p.add_argument("--endpoint", default="stress_transfer.csv")
    p.add_argument("--output", default="sky_scenarios.csv")
    p.add_argument("--cutoff", type=float, default=100)
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--max-step", type=float, default=.12)
    a = p.parse_args()
    run(a.angular, a.endpoint, a.output, a.cutoff, a.order, a.max_step)
