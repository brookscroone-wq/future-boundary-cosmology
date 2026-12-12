"""Check selected tensor spectra using CAMB's internal primordial-table integrator.

Requires CAMB 1.6.6, NumPy and SciPy. An endpoint CSV must contain q and T_inf.
This script is independent of the external angular projection and does not use
its transfer grids or ratio tables. The angular likelihood uses 2 <= ell <= 200.
"""
import argparse
import csv
from pathlib import Path
import sys

import camb
from camb.initialpower import SplinedInitialPower
import numpy as np
from scipy.interpolate import CubicSpline


def run(inputs, accuracy, intk):
    ell = np.arange(2, 201)
    model = camb.CAMBparams()
    model.set_cosmology(H0=67.4, ombh2=.0224, omch2=.315*.674**2-.0224,
                        mnu=0, nnu=3.044, tau=.054, TCMB=2.7255, YHe=.2454)
    model.set_accuracy(AccuracyBoost=accuracy, lAccuracyBoost=accuracy,
                       lSampleBoost=50)
    model.Accuracy.AccurateBB = True
    model.Accuracy.SourcekAccuracyBoost = accuracy
    model.Accuracy.IntkAccuracyBoost = intk
    model.WantTensors, model.WantScalars, model.DoLensing = True, False, False
    model.max_l_tensor, model.max_eta_k_tensor = 310, 1600
    scalar_amp, tensor_ratio = 2.1e-9, .01
    model.InitPower.set_params(As=scalar_amp, ns=.965, nt=0, r=tensor_ratio)
    result = camb.get_results(model)
    baseline = result.get_tensor_cls(lmax=200, raw_cl=True)[ell, 2].copy()
    wave = np.geomspace(1e-10, 5., 100001)
    q = wave * 299792.458 / 67.4
    rows = []
    for endpoint in inputs:
        qfile, signed = np.loadtxt(endpoint, delimiter=',', skiprows=1).T
        t = np.zeros(q.shape)
        use = q <= qfile[-1]
        t[use] = CubicSpline(qfile, signed)(q[use])
        for alpha in (1, 4, 1000):
            primordial = SplinedInitialPower()
            pk = tensor_ratio * scalar_amp / (1 + alpha * t**2)
            primordial.set_tensor_log_regular(wave[0], wave[-1], pk)
            result.power_spectra_from_transfer(primordial, silent=True)
            ratio = result.get_tensor_cls(lmax=200, raw_cl=True)[ell, 2] / baseline
            x = ratio - 1
            kl = .5 * np.dot(2 * ell + 1, x - np.log1p(x))
            rows.append((Path(endpoint).stem, accuracy, intk, alpha, ratio[0], ratio[3], kl))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('endpoint', nargs='+')
    parser.add_argument('--accuracy', type=float, default=3.)
    parser.add_argument('--intk', type=float, default=12.)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(['endpoint', 'accuracy', 'intk_boost', 'alpha',
                     'ratio_l2', 'ratio_l5', 'D_lmax200_nats'])
    writer.writerows(run(args.endpoint, args.accuracy, args.intk))
