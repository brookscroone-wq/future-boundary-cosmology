"""CAMB primary BB optical-depth and duration checks at a single endpoint coupling.

Run alongside project_sky.py, or pass the sky code directory. Input files are
the fiducial CAMB angular transfer and signed terminal response of the manuscript.
All changed reionization histories belong to the unweighted reference model.
"""
import argparse
import csv
import sys
from pathlib import Path

import camb
import numpy as np


def null_bb(tau, duration, ells, accuracy):
    p = camb.CAMBparams()
    p.set_cosmology(H0=67.4, ombh2=.0224, omch2=.315*.674**2-.0224,
                    mnu=0, nnu=3.044, tau=tau, TCMB=2.7255, YHe=.2454)
    p.Reion.delta_redshift = duration
    p.InitPower.set_params(As=2.1e-9, ns=.965, r=.01, nt=0)
    p.WantTensors, p.WantScalars, p.DoLensing = True, False, False
    p.max_l_tensor = 310
    p.max_eta_k_tensor = 1600
    p.set_accuracy(AccuracyBoost=accuracy, lAccuracyBoost=accuracy, lSampleBoost=50)
    p.Accuracy.AccurateBB = True
    p.Accuracy.SourcekAccuracyBoost = accuracy
    p.Accuracy.IntkAccuracyBoost = 2*accuracy
    s = camb.get_results(p).get_tensor_cls(lmax=300, raw_cl=True, CMB_unit="muK")
    return p.Reion.get_zre(p), s[ells, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projector-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--angular", default="angular_final.npz")
    parser.add_argument("--endpoint", default="stress_transfer.csv")
    parser.add_argument("--alpha", type=float, default=17011.2)
    parser.add_argument("--accuracy", type=float, default=3.)
    parser.add_argument("--output", default="reionization_check.csv")
    args = parser.parse_args()
    sys.path.insert(0, str(args.projector_dir.resolve()))
    from project_sky import Projection, kl

    p = Projection(args.angular, args.endpoint, cutoff=100., order=6, max_step=.06)
    cut = p.ell <= 200
    ell = p.ell[cut]
    fixed = p.bb[cut]
    ratio = p.ratios(args.alpha)[cut]
    alt = fixed * ratio
    settings = [(.054,.5), (.047,.5), (.061,.5), (.054,1.5)]
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha","null_tau","null_tanh_width_dz","null_midpoint_redshift",
                         "C2_null_relative","C5_null_relative","C80_null_relative",
                         "D_ell2_5_fixed_r","D_ell2_200_fixed_r","D_ell2_200_profile_null_r",
                         "profile_null_r_relative_to_truth"])
        for tau, duration in settings:
            midpoint, null = null_bb(tau, duration, ell, args.accuracy)
            relative = null / fixed
            if (tau,duration)==(.054,.5) and not np.allclose(relative,1,rtol=3e-5):
                raise ValueError("Fiducial CAMB does not reproduce archived spectrum.")
            alt_over_null = alt / null
            gain = np.average(alt_over_null, weights=2*ell+1)
            small = ell <= 5
            rows = [args.alpha, tau, duration, midpoint,
                    *relative[np.searchsorted(ell,[2,5,80])],
                    kl(alt_over_null[small], ell[small]), kl(alt_over_null, ell),
                    kl(alt_over_null/gain, ell), gain]
            writer.writerow([f"{v:.11g}" for v in rows])
            f.flush()


if __name__ == "__main__":
    main()
