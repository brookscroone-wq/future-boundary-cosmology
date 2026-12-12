"""Validate the maximum joint upper bound by adaptive Fourier inversion."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from power_bound import pair_power, SIZE, enclosing_pair
from enclose import project_many
from joint import pair_ratios

HERE = Path(__file__).resolve().parent


def cdf(z, weights, nu):
    std = np.sqrt(2 * np.dot(weights**2, nu))
    def f(t):
        if not t:
            return -z
        u = 2*t*weights/std
        return (np.exp(-0.25 * nu @ np.log1p(u*u)) *
                np.sin(0.5*nu @ (np.arctan(u)-u) - t*z) / t)
    integral, err = quad(f, 0, np.inf, epsrel=1e-11, epsabs=1e-11, limit=600)
    assert err < 1e-9
    return 0.5-integral/np.pi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sky', type=Path, required=True)
    parser.add_argument('--angular', type=Path, default=Path('angular_all.npz'))
    parser.add_argument('--tensor-only',action="store_true")
    parser.add_argument('--refit',action="store_true")
    args=parser.parse_args()
    if args.refit:
        args.tensor_only = True
    prefix = 'tensor' if args.tensor_only else 'joint'
    if args.refit:
        prefix = 'refit'
    values = np.loadtxt(HERE/f'{prefix}_intervals.csv',delimiter=',',skiprows=1)
    index = np.argmax(values[:,-1])
    worst = values[index]
    raw = np.load(args.angular)
    alpha = np.geomspace(worst[0],worst[1],9)
    A,B = project_many(raw,args.sky/'stress_transfer.csv',alpha,worst[2:3])
    nu = np.repeat(2*raw['ell']+1,3)
    scalar = 0. if args.tensor_only else raw['scalar']
    ratios = np.array([pair_ratios(a*3.6+scalar,B[0]*3.6+scalar).ravel() for a in A])
    assert np.all(np.diff(ratios,axis=0) < 5e-13)
    enclosed, dfs = enclosing_pair(ratios[-1],ratios[0],nu)
    crit_alt = 1-enclosed
    crit_null = crit_alt/enclosed
    z0 = brentq(lambda z: cdf(z,crit_null,dfs)-SIZE,-7.,0.)
    threshold = np.dot(crit_null,dfs) + z0*np.sqrt(2*dfs @ (crit_null**2))
    z1 = (threshold - np.dot(crit_alt,dfs)) / np.sqrt(2 * dfs @ (crit_alt**2))
    result = cdf(z1,crit_alt,dfs)
    fine = pair_power(enclosed,dfs,order=96)
    direct = [pair_power(r,nu) for r in ratios]
    assert max(direct)<result
    assert max(abs(result-worst[-1]),abs(result-fine))<1.e-8
    summary = dict(worst_bin=int(index),quadrature_48=float(worst[-1]),
                   quadrature_96=float(fine),adaptive=float(result),
                   tested_inside_bin=alpha.tolist(),power_at_tested_points=direct,
                   between_pair_min=float(min(enclosed)), between_pair_max=float(max(enclosed)))
    print(summary)
    (HERE/f'{prefix}_check.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
