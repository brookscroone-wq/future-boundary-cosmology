"""Two fixed primary-B benchmarks, with and without a primordial cutoff.

Run in the supplement root with 'python primary_benchmarks.py'.  Columns size
and power are probabilities.  The alternatives use the same spectra as the
joint-grid analysis. The separate continuous b search for the B-only
comparison is in priority/controls.csv (Dust_6).
"""
import argparse
import csv
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from scipy.optimize import brentq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path, default=Path('primary_benchmarks.csv'))
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / 'core'), str(args.root / 'statcheck')]
    from power_bound import pair_power, SIZE
    from staircase import Fourier

    rows = []
    for tag in ('shared', 'refined'):
        with np.load(args.root / 'core' / (tag + '.npz')) as z:
            ell = z['ell']
            assert np.array_equal(ell, np.arange(2, 201))
            nu = 2 * ell + 1
            for alpha, b0 in [(1e5, 4.), (17011.2230021, 2.968465)]:
                j = np.flatnonzero(z['alpha'] == alpha).item()
                for b in (0., b0):
                    i = np.argmin(abs(z['knee'] - b))
                    r = z['f'][j, :, 2] / z['gt'][i, :, 2]
                    kl = .5 * nu @ ((r - 1.) - np.log(r))
                    power = pair_power(r, nu)
                    # Check continuous quadrature by periodic Fourier inversion.
                    null = Fourier((1. - r) / r, nu)
                    target = Fourier(1. - r, nu)
                    t = brentq(lambda x: null.cdf_z(x) - SIZE, -10., 0.)
                    cut = null.mean + t * null.sd
                    p = target.cdf_z((cut - target.mean) / target.sd)
                    assert abs(power - p) < 1.e-9
                    rows.append(dict(grid=tag, alpha=alpha, b=z['knee'][i],
                                     size=SIZE, kl_nats=kl, power=power,
                                     inversion_abs_diff=abs(power - p)))
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
