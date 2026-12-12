"""Generate unweighted primary sky spectra and all tensor transfers."""
from pathlib import Path
import argparse
import numpy as np
import camb


def generate(acc, out):
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=67.4, ombh2=0.0224, omch2=.315*.674**2-.0224, mnu=0,
        nnu=3.044, tau=.054, TCMB=2.7255, YHe=.2454)
    pars.InitPower.set_params(As=2.1e-9, ns=.965, r=.01, nt=0)
    pars.WantTensors = True
    pars.WantScalars = False
    pars.DoLensing = False
    pars.max_l_tensor = 310
    pars.max_eta_k_tensor = 1600
    pars.set_accuracy(AccuracyBoost=acc, lAccuracyBoost=acc, lSampleBoost=50)
    pars.Accuracy.AccurateBB = True
    pars.Accuracy.SourcekAccuracyBoost = acc
    pars.Accuracy.IntkAccuracyBoost = 2 * acc
    tensors = camb.get_results(pars)
    td = tensors.get_cmb_transfer_data("tensor")
    subset = td.L <= 200
    ell = td.L[subset]
    assert np.array_equal(ell, np.arange(2, 201))
    tensor = tensors.get_tensor_cls(lmax=200, raw_cl=True, CMB_unit="muK")[ell,:]
    delta = td.delta_p_l_k[:, subset, :]
    print("Tensors", tensor[0], delta.shape, flush=True)
    scalars = pars.copy()
    scalars.WantTensors = False
    scalars.WantScalars = True
    scalars.InitPower.set_params(As=2.1e-9, ns=.965, r=0, nt=0)
    scalars.set_for_lmax(500, lens_potential_accuracy=0)
    scalars.set_accuracy(AccuracyBoost=2, lAccuracyBoost=2, lSampleBoost=1)
    scalars.Accuracy.SourcekAccuracyBoost = 1
    scalars.Accuracy.IntkAccuracyBoost = 1
    scalars.DoLensing = False
    result = camb.get_results(scalars)
    scalar = result.get_unlensed_scalar_cls(lmax=200, raw_cl=True, CMB_unit="muK")[ell,:]
    print("Scalars", scalar[0], flush=True)
    np.savez_compressed(out, q=td.q*299792.458/67.4, ell=ell, tensor=tensor, scalar=scalar,
                        delta=delta, cal=np.pi/4*2.1e-11*(pars.TCMB*1e6)**2,
                        camb_version=np.asarray(camb.__version__), accuracy=acc)
    print("Wrote",out,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("angular_all.npz"))
    p.add_argument("--accuracy", type=float, default=3.)
    args = p.parse_args()
    generate(args.accuracy, args.output)
