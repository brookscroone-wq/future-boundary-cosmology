"""Generate tensor transfer functions and fiducial lensing power with CAMB 1.6.6.

Use with the companion project_sky.py. Transfer files can be regenerated from
this script; parameters use massless neutrinos with the Planck-calibrated
matter density of the tensor example. Set OMP_NUM_THREADS to suit the machine.
"""

import argparse

import camb
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="angular_transfer.npz")
    parser.add_argument("--accuracy", default=2.0, type=float)
    parser.add_argument(
        "--lens", action="store_true", help="include scalar-lensing spectrum"
    )
    parser.add_argument(
        "--check-template", help="signed q,T_inf CSV for direct CAMB check"
    )
    args = parser.parse_args()
    p = camb.CAMBparams()
    p.set_cosmology(
        H0=67.4,
        ombh2=0.0224,
        omch2=0.315 * 0.674**2 - 0.0224,
        mnu=0,
        nnu=3.044,
        tau=0.054,
        TCMB=2.7255,
        YHe=0.2454,
    )
    p.InitPower.set_params(As=2.1e-9, ns=0.965, r=0.01, nt=0)
    p.WantTensors = True
    p.WantScalars = False
    p.DoLensing = False
    p.max_l_tensor = 310
    p.max_eta_k_tensor = 1600
    accuracy = args.accuracy
    p.set_accuracy(AccuracyBoost=accuracy, lAccuracyBoost=accuracy, lSampleBoost=50)
    p.Accuracy.AccurateBB = True
    p.Accuracy.SourcekAccuracyBoost = accuracy
    p.Accuracy.IntkAccuracyBoost = 2 * accuracy
    result = camb.get_results(p)
    dls = result.get_tensor_cls(lmax=300, raw_cl=True, CMB_unit="muK")
    trans = result.get_cmb_transfer_data("tensor")
    subset = trans.L <= 300
    ell = trans.L[subset]
    if not np.array_equal(ell, np.arange(2, 301)):
        raise ValueError("Missing multipoles")
    delta = trans.delta_p_l_k[2, subset, :]
    cbb = dls[ell, 2]
    # CAMB tensor-source normalization for its line-of-sight transfer.
    # The factor cancels in all ratios; test the absolute flat-spectrum result.
    cal = np.pi / 4 * 2.1e-9 * 0.01 * (p.TCMB * 1e6) ** 2
    reconstructed = cal * np.trapezoid(delta**2, np.log(trans.q), axis=1)
    err = np.max(abs(reconstructed / cbb - 1))
    arrays = dict(
        q=trans.q * 299792.458 / 67.4,
        ell=ell,
        delta=delta,
        bb=cbb,
        camb_version=np.array(camb.__version__),
        baseline_calibration=cal,
        accuracy=accuracy,
        baseline_max_rel_error=err,
    )
    print(
        "Flat-spectrum reconstruction fractional error (all multipoles)",
        err,
        flush=True,
    )
    if args.check_template:
        from scipy.interpolate import CubicSpline

        endpoint = np.loadtxt(args.check_template, delimiter=",", skiprows=1)
        final = CubicSpline(endpoint[:, 0], endpoint[:, 1], extrapolate=False)
        qk = np.linspace(1e-4, endpoint[-1, 0], 40001)
        outside = np.array([2 * qk[-1], 1e4])
        k = np.r_[qk, outside] * 67.4 / 299792.458
        checks = []
        for alpha in [1.0, 4.0, 100.0]:
            frac = np.r_[1 / (1 + alpha * final(qk) ** 2), 1.0, 1.0]
            init = camb.initialpower.SplinedInitialPower()
            init.set_tensor_table(k, 2.1e-11 * frac)
            init.set_scalar_table(k, 2.1e-9 * (k / 0.05) ** (-0.035))
            result.power_spectra_from_transfer(init)
            check = (
                result.get_tensor_cls(lmax=300, raw_cl=True, CMB_unit="muK")[ell, 2]
                / cbb
            )
            checks.append(check)
        arrays["direct_alpha"] = np.array([1.0, 4.0, 100.0])
        arrays["direct_ratio"] = np.array(checks)
        print("Direct CAMB quadrupole checks", arrays["direct_ratio"][:, 0], flush=True)
    if args.lens:
        q = p.copy()
        q.WantScalars = True
        q.WantTensors = False
        q.InitPower.set_params(As=2.1e-9, ns=0.965, r=0, nt=0)
        q.DoLensing = True
        q.set_accuracy(AccuracyBoost=1.5, lAccuracyBoost=1.5, lSampleBoost=1)
        q.Accuracy.SourcekAccuracyBoost = 1
        q.Accuracy.IntkAccuracyBoost = 1
        q.set_for_lmax(2200, lens_potential_accuracy=1)
        q.Accuracy.AccurateBB = True
        lens_results = camb.get_results(q)
        arrays["lensing"] = lens_results.get_lensed_scalar_cls(
            lmax=300, raw_cl=True, CMB_unit="muK"
        )[ell, 2]
    np.savez_compressed(args.output, **arrays)
    print(
        "Saved",
        args.output,
        "multipoles",
        ell[0],
        ell[-1],
        "wave grid points",
        len(trans.q),
        flush=True,
    )


if __name__ == "__main__":
    main()
