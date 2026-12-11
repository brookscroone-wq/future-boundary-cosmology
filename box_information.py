"""Ideal periodic-box information benchmark for the endpoint tensor template.

Run `python box_information.py > box_information.csv` next to tensor_example.py.
The box provides independent, noise-free, unprojected Gaussian Fourier modes.
The baseline primordial spectrum is held fixed. This is not a sky forecast.
"""

import csv
from itertools import product
import math
import sys

import numpy as np

from tensor_example import transfer


BOX_SIDES = (4.0, 2 * math.pi, 12.0)  # L H0/c
CUTOFFS = (3.0, 5.0)  # k c/H0
STRENGTHS = (1.0, 4.0)


def maximum_squared_radius(cutoff, fundamental):
    # Include the boundary shell under rounding, e.g. in the L H0/c=2π box.
    value = (cutoff / fundamental) ** 2
    return math.floor(math.nextafter(value, math.inf))


def lattice_shells(maximum_squared):
    extent = math.isqrt(maximum_squared)
    coordinates = range(-extent, extent + 1)
    counts = np.zeros(maximum_squared + 1, dtype=int)
    for i, j, k in product(coordinates, repeat=3):
        squared = i * i + j * j + k * k
        if 0 < squared <= maximum_squared:
            counts[squared] += 1
    radii_squared = np.flatnonzero(counts)
    return radii_squared, counts[radii_squared]


def two_polarization_kl_per_vector(a):
    # r=1/(1+a); each real scalar d.o.f. contributes (r-1-log r)/2.
    # The ±k pair carries two real d.o.f. per polarization. A sum over the
    # full lattice thus uses one real d.o.f. per signed vector and polarization.
    contribution = np.log1p(a) - a / (1 + a)
    small = a < 1e-4
    x = a[small]
    contribution[small] = x**2 * (0.5 - x * (2 / 3 - 0.75 * x))
    return contribution


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("L_H0_over_c", "q_max", "q_min", "distinct_radii",
                     "signed_wavevectors", "real_tensor_dof", "alpha", "KL_nats"))
    for side in BOX_SIDES:
        fundamental = 2 * math.pi / side
        max_squared = maximum_squared_radius(max(CUTOFFS), fundamental)
        squared, shell_sizes = lattice_shells(max_squared)
        if np.any(shell_sizes % 2):
            raise ArithmeticError("Every nonzero wavevector must have its conjugate.")
        t_squared = transfer(fundamental * np.sqrt(squared)) ** 2
        for cutoff in CUTOFFS:
            selected = squared <= maximum_squared_radius(cutoff, fundamental)
            counts = shell_sizes[selected]
            vectors = int(counts.sum())
            for alpha in STRENGTHS:
                contributions = two_polarization_kl_per_vector(alpha * t_squared[selected])
                divergence = math.fsum(counts * contributions)
                writer.writerow((f"{side:.12g}", f"{cutoff:g}", f"{fundamental:.12g}",
                                 len(counts), vectors, 2 * vectors, f"{alpha:g}",
                                 f"{divergence:.12g}"))


if __name__ == "__main__":
    main()
