"""Constructive level-controlled test for a shared scalar + tensor turnover.

A decision requires both a small B score and a large TE score. For every
choice of the unknown scale c, at least one component is calibrated
conservatively. The pivot is chosen with theoretical covariances only.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2
from power_bound import SignedLaw,pair_power,SIZE
from joint import pair_ratios
import csv,sys
KEY=17011.2230021

def upper_or_reduced(rat,nu):
    keep=np.abs(rat-1)>1.e-9
    if not np.any(keep):return SIZE
    v=rat[keep]
    d=nu[keep]
    # For reduced lower tests, evaluate at no more than 5.5 sd, which is
    # conservative by monotonicity. Omit less informative coordinates.
    if len(v)==1:
        if v[0]<1:return chi2.cdf(chi2.ppf(SIZE,d[0])/v[0],d[0])
        return chi2.sf(chi2.isf(SIZE,d[0])/v[0],d[0])
    p0=SignedLaw((1-v)/v,d,order=48)
    p1=SignedLaw(1-v,d,order=48)
    t=brentq(lambda z:p0.cdf_z(z)-SIZE,-12,0)
    u=((1-v)**2/v @ d + t*p0.std)/p1.std
    return min(1.,max(0.,p1.cdf_z(min(5.5,u))))

def study(filename):
    with np.load(filename+'.npz') as z:
        ell,k,aa,fs,gs,gt=[z[x] for x in ['ell','knee','alpha','f','gs','gt']]
    v=2*ell+1
    v3=np.repeat(v,3)
    results=[]
    for r in [.01,.001,.036]:
        for a in [KEY,1e5,1e6,1e7,1e8]:
            target=gs[0]+r/.01*fs[np.argmin(abs(aa-a))]
            for eta in [0.,.05,.1,.25,.5,.75,1.]:
                if r!=.01 and eta not in [0.,.25,1.]:continue
                null=(1.-eta)*gs[0]+eta*gs+r/.01*gt
                R=np.array([pair_ratios(target,g) for g in null])
                delta=R.reshape(len(k),-1)-1
                D=.5*(delta-np.log1p(delta))@v3
                opt=np.argmin(D)
                # A single admissible pair gives an upper bound. No optimality
                # of the selected cutoff is needed. Search a few more neighbors.
                pairs=sorted(set([opt,0]+[j for j in range(opt-4,opt+5) if 0<=j<len(k)]))
                top,j=min((pair_power(R[j].ravel(),v3),j) for j in pairs)
                best=(0.,0.,0.,0.)
                if eta>0:
                    def score(x):
                        # Only ell=2..30 for the constructive lower test.
                        rb=R[x,:29,0]
                        rt=R[x,:29,1:].ravel()
                        pb=upper_or_reduced(np.minimum(rb,1.),v[:29])
                        pt=upper_or_reduced(np.maximum(rt,1.),np.repeat(v[:29],2))
                        return pb*pt,k[x],pb,pt
                    # Any fixed pivot is valid. Bracket using B vs TE powers.
                    lo,hi=0,np.searchsorted(k, min(29.,1.15*(.04*a)**(1./6)))
                    while hi-lo>6:
                        m=(hi-lo)//3
                        x,y=score(lo+m),score(hi-m)
                        best=max(best,x,y)
                        if x[0]<y[0]:lo+=m
                        else:hi-=m
                    best=max(best,*[score(x) for x in range(lo,hi+1)])
                results.append([r,a,eta,k[opt],D[opt],k[j],top,*best])
                print('r=%.3g a=%.6g link=%.2f D=%.5g upper=%.6g lower=%.6g pivot=%.6g'%(r,a,eta,D[opt],top,best[0],best[1]),flush=True)
    np.savetxt(filename+'_frontier.csv',results,delimiter=',',fmt='%.14g',comments='',
        header='r,alpha,eta_min,c_D,D_nats,c_upper,pair_upper,pivot_lower,pivot,power_B_cap,power_TE_cap')
if __name__=='__main__':study(sys.argv[1] if len(sys.argv)>1 else 'shared')

