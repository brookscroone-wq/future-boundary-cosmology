"""Compute fixed-amplitude, lower-tail test power on the projected full sky.

Example with project_sky.py and its input files in a sibling directory:
  python calculate_sky_power.py --projector-dir . \
      --angular angular_final.npz --endpoint stress_transfer.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from sky_power import operating_power, DEFAULT_SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projector-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--angular', required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--out', default='sky_power')
    parser.add_argument('--lmax', type=int, nargs='+', default=[200,300])
    parser.add_argument('--scan-count',type=int,default=33)
    parser.add_argument('--size',type=float,default=DEFAULT_SIZE)
    parser.add_argument('--root-target',type=float,default=.5)
    parser.add_argument('--cutoff',type=float,default=100)
    parser.add_argument('--order',type=int,default=6)
    parser.add_argument('--max-step',type=float,default=.06)
    args = parser.parse_args()
    sys.path.insert(0,str(args.projector_dir.resolve()))
    from project_sky import Projection
    p = Projection(args.angular,args.endpoint,args.cutoff,args.order,args.max_step)
    options = ['primary']
    if np.any(p.lens):
        options.append('primary_plus_fixed_gaussian_lensing')
    def evaluate(alpha, lmax, option):
        use = p.ell <= lmax
        ratios = p.ratios(alpha)[use]
        if option != 'primary':
            s, b = p.bb[use],p.lens[use]
            ratios = (s*ratios+b)/(s+b)
        return operating_power(p.ell[use],ratios,args.size)

    with open(args.out+'_scan.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['alpha','lmax','experiment','size','power','D_KL_nats'])
        for alpha in np.unique(np.r_[np.logspace(0,8,args.scan_count),4]):
            for lmax in args.lmax:
                for option in options:
                    v = evaluate(alpha,lmax,option)
                    writer.writerow([f'{alpha:.12g}',lmax,option,f'{v.size:.12g}',
                                     f'{v.power:.12g}',f'{v.divergence:.12g}'])
    with open(args.out+'_thresholds.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['lmax','experiment','size','power_target','alpha','D_KL_nats'])
        for lmax in args.lmax:
            for option in options:
                crossing = brentq(lambda t:evaluate(10**t,lmax,option).power-args.root_target,
                                  0,8,xtol=1e-7)
                alpha = 10**crossing
                r = evaluate(alpha,lmax,option)
                writer.writerow([lmax,option,f'{args.size:.12g}',args.root_target,
                                 f'{alpha:.12g}',f'{r.divergence:.12g}'])
                print(lmax,option,alpha,r,flush=True)

if __name__ == '__main__':
    main()
