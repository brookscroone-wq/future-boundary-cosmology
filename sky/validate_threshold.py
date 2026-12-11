"""Simulate skies at a supplied threshold as a check on the characteristic-function result."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sky_power import operating_power


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projector-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--angular',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--alpha',type=float,required=True)
    parser.add_argument('--lmax',type=int,default=200)
    parser.add_argument('--samples',type=int,default=500000)
    args=parser.parse_args()
    sys.path.insert(0,str(args.projector_dir.resolve()))
    from project_sky import Projection
    p=Projection(args.angular,args.endpoint)
    mask=p.ell<=args.lmax
    ratio=p.ratios(args.alpha)[mask]
    ell=p.ell[mask]
    result=operating_power(ell,ratio)
    weights=np.vstack(((1-ratio)/ratio,1-ratio)).T/result.statistic_scale
    rng=np.random.default_rng(20261211)
    hits=np.zeros(2,dtype=int)
    for s in range(0,args.samples,2000):
        sample=rng.chisquare(2*ell+1, size=(min(2000,args.samples-s),len(ell)))
        hits+=np.sum(sample@weights <= result.critical_statistic,axis=0)
    estimates=hits/args.samples
    se=np.sqrt(estimates*(1-estimates)/args.samples)
    print(json.dumps({'alpha':args.alpha,'ell_max':args.lmax,'simulated_skies':args.samples,
                      'seed':20261211,'nominal_size_and_power':[result.size,result.power],
                      'mc_size_and_power':estimates.tolist(),'mc_standard_errors':se.tolist()},
                     indent=2))
    if np.any(np.abs(estimates-[result.size,result.power]) > 5*se):
        raise ArithmeticError('Simulation disagrees with distribution inversion.')


if __name__=='__main__':
    main()
