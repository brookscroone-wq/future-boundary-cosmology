"""Use the exactly calibrated pre-specified test as a control variate for the scan.

Run next to scan_calibration.py and sky_power.py with scan_templates.csv present.
The same draws go into both test indicators within each simulation. Null and
alternative samples are independent. A near-threshold reference coupling is
fixed in advance. Replacing its empirical exceedance rate with the exact rate
does not change the population calibration or power of the scan.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scan_calibration import Search, SIZE, LMAX


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--templates",default="scan_templates.csv")
    p.add_argument("--output",default="scan_paired.json")
    p.add_argument("--power-directory",type=Path,default=Path("."))
    p.add_argument("--null-skies",type=int,default=4_000_000)
    p.add_argument("--alternative-skies",type=int,default=240_000)
    args=p.parse_args()
    sys.path.insert(0,str(args.power_directory.resolve()))
    from sky_power import operating_power, ChiSquareSum
    tab=np.loadtxt(args.templates,delimiter=",",skiprows=1)
    curve=PchipInterpolator(tab[:,0],tab[:,1:],axis=0)
    search=Search(tab[::2,0],tab[::2,1:])
    ell=np.arange(2,LMAX+1)
    reference=curve(np.log10(17011.223))
    chk=operating_power(ell,reference,SIZE,tolerance=1e-9)
    ucrit=chk.critical_statistic*chk.statistic_scale
    w0=(1/reference-1)
    n=args.null_skies; na=args.alternative_skies
    rng=np.random.default_rng(21233)
    scan=np.empty(n); ref=np.zeros(n,dtype=bool)
    for a in range(0,n,8192):
        b=min(n,a+8192)
        sample=rng.chisquare(search.dof,size=(b-a,len(ell)))
        scan[a:b]=np.maximum(0,(search.constant-sample@search.weights).max(axis=1))
        ref[a:b]=sample@w0 < ucrit
    rank=n-ref.sum()
    crit=float(np.partition(scan,rank)[rank])
    dis=int(np.count_nonzero((scan>crit)!=ref))
    allowance=int(np.ceil(2.25*np.sqrt(dis)))
    cr_lo,cr_hi=np.partition(scan,[rank-allowance,rank+allowance])[[rank-allowance,rank+allowance]]
    alt=np.random.default_rng(31939).chisquare(search.dof,size=(na,len(ell)))
    def adjusted_power(alpha,critical,error_sign=0):
        F=curve(np.log10(alpha))
        wp=w0*F
        pref=ChiSquareSum(wp/max(wp),search.dof).cdf(ucrit/max(wp),2e-9)
        delta=0; discord=0
        for a in range(0,na,4096):
            b=min(na,a+4096)
            x=alt[a:b]*F
            hits=(search.constant-x@search.weights).max(axis=1)>critical
            refhits=x@w0 < ucrit
            delta+=int(hits.sum())-int(refhits.sum())
            discord+=int(np.count_nonzero(hits!=refhits))
        return pref+delta/na+error_sign*2.25*np.sqrt(discord/na)/np.sqrt(na)
    def crossing(c,sign):
        return 10**brentq(lambda a: adjusted_power(10**a,c,sign)-.5,4.18,4.30,xtol=2e-6)
    center=crossing(crit,0)
    lo=crossing(cr_lo,1);hi=crossing(cr_hi,-1)
    result=dict(positive_grid_count=129,null_draws=n,alternative_draws=na,
          seeds=[21233,31939],anchor_alpha=17011.223,null_critical=crit,null_discordant=dis,
          null_critical_interval=[float(cr_lo),float(cr_hi)],target_size=SIZE,
          power_at_anchor=adjusted_power(17011.223,crit),alpha50=center,
          alpha50_approx_joint_MC95=[lo,hi],method="paired difference in tail probabilities; normal intervals for discordant indicators, Bonferroni, rounded up")
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
