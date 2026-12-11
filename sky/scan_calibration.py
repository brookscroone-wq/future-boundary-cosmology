"""Calibrate finite-grid searches for tensor suppression on noiseless primary skies.

Use with project_sky.py in the same directory, or specify --projector-directory.
The --templates CSV stores the search spectra; if available, no CAMB grid is
needed. Alternative spectra close to the power crossing use a monotone cubic
interpolation of the dense projected templates. The code checks that
interpolation against a disjoint, staggered set of projected spectra.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.stats import binom

SIZE = 0.0013498980316300933
LMAX = 200
SEEDS = [314159, 271828, 161803]


def get_templates(args):
    if args.templates.is_file():
        tab = np.loadtxt(args.templates, delimiter=",", skiprows=1)
        return tab[:,0], tab[:,1:]
    sys.path.insert(0,str(args.projector_directory.resolve()))
    from project_sky import Projection
    projection = Projection(args.angular,args.endpoint,100,6,.06)
    log10alpha = np.linspace(0,8,257)
    values = np.array([projection.ratios(10.**x)[projection.ell<=LMAX] for x in log10alpha])
    names = ["log10alpha"] + [f"F{j}" for j in range(2,LMAX+1)]
    np.savetxt(args.templates, np.column_stack([log10alpha,values]), delimiter=",",
               fmt="%.15g", header=",".join(names),comments="")
    return log10alpha,values


class Search:
    def __init__(self,log_grid,f):
        self.log_grid = log_grid
        self.f = f
        self.dof = 2*np.arange(2,LMAX+1)+1
        self.weights = .5*(1/f - 1).T
        self.constant = -.5*(np.log(f)*self.dof).sum(axis=1)

    def null_distribution(self,n,seed):
        rng = np.random.default_rng(seed)
        output = np.zeros((n,3))
        for start in range(0,n,8192):
            length=min(8192,n-start)
            x = rng.chisquare(self.dof,size=(length,len(self.dof)))
            scores = self.constant-x@self.weights
            # Null log LR=0 is a member of all three searches.
            for j,stride in enumerate([4,2,1]):
                output[start:start+length,j]=np.maximum(0,scores[:,::stride].max(axis=1))
        return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projector-directory",type=Path,default=Path("."))
    p.add_argument("--angular",default="angular_final.npz")
    p.add_argument("--endpoint",default="stress_transfer.csv")
    p.add_argument("--templates",type=Path,default=Path("scan_templates.csv"))
    p.add_argument("--output",type=Path,default=Path("scan_calibration.json"))
    p.add_argument("--n-calibration",type=int,default=1_500_000)
    p.add_argument("--n-holdout",type=int,default=500_000)
    p.add_argument("--n-alternative",type=int,default=120_000)
    args=p.parse_args()
    grid,values=get_templates(args)
    search=Search(grid[::2],values[::2])
    interpolator=PchipInterpolator(search.log_grid,search.f,axis=0)
    kw=(grid>=4)&(grid<=4.6);kw[::2]=False
    err=float(np.max(abs(interpolator(grid[kw])-values[kw])))
    # Reuse independent alternative draws for smooth power comparisons.
    # These draws never enter the calibration or the held-out null check.
    cal=np.sort(search.null_distribution(args.n_calibration,SEEDS[0]),axis=0)
    holdout=search.null_distribution(args.n_holdout,SEEDS[1])
    alt=np.random.default_rng(SEEDS[2]).chisquare(search.dof,
             size=(args.n_alternative,len(search.dof)))
    n=len(cal); na=len(alt)
    # Order statistics bracket the population critical/median values. Each
    # component uses two-sided 97.5% coverage; Bonferroni gives joint >=95%.
    i_crit = int(round((n+1)*(1-SIZE)))-1
    null_interval=binom.ppf([.0125,.9875],n,1-SIZE).astype(int)
    alt_interval=binom.ppf([.0125,.9875],na,.5).astype(int)
    output=[]
    for j,stride in enumerate([4,2,1]):
        w=search.weights[:,::stride]
        intercept=search.constant[::stride]
        critical=float(cal[i_crit,j])
        def root(index,threshold):
            def fn(a):
                f=interpolator(a)
                stats=np.empty(na)
                for start in range(0,na,4096):
                    end=min(na,start+4096)
                    scores=intercept-(alt[start:end]*f)@w
                    stats[start:end]=np.maximum(0,scores.max(axis=1))
                return np.partition(stats,index)[index]-threshold
            return 10.**brentq(fn,4,4.6,xtol=4e-6)
        median=root(na//2,critical)
        lower=upper=None
        if j==2:
            lower=root(int(alt_interval[1]),float(cal[null_interval[0]-1,j]))
            upper=root(int(alt_interval[0]-1),float(cal[null_interval[1],j]))
        power0=float(np.mean(holdout[:,j]>critical))
        output.append(dict(positive_grid_size=len(intercept),critical_log_likelihood_ratio=critical,
              held_out_size=power0,held_out_standard_error=float(np.sqrt(power0*(1-power0)/len(holdout))),
              alpha_power50=median, alpha_power50_mc95_lower=lower,alpha_power50_mc95_upper=upper))
        print(output[-1],flush=True)
    o={"seed_order_cal_holdout_alt":SEEDS,"n_calibration":n,"n_holdout":len(holdout),"n_alternative":na,
       "target_null_size":SIZE,"ell_max":LMAX,"min_positive_alpha":1,"max_alpha":1e8,
       "max_absolute_interpolation_error_near_crossing":err,"tests":output}
    args.output.write_text(json.dumps(o,indent=2)+"\n")


if __name__=="__main__":
    main()
