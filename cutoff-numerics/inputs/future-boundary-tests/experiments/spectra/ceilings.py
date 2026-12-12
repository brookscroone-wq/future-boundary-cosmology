"""Exact-moment probability bounds for composite smooth-spectrum rivals.

For each bin we use a fixed admissible comparison and bound moments of the
Gaussian likelihood ratio via its endpoint values. The minimizing exponent is
chosen numerically. Any feasible exponent gives a valid inequality.
"""
from pathlib import Path
import sys
import csv

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from envelope import binary_upper,component

SIZE=ndtr(-3.)


def ceiling(e1,e2,dof):
    low,high=np.minimum(e1,e2),np.maximum(e1,e2)
    if np.any(low<=0):
        raise ValueError('Require positive variances')
    # s=1+t, with the denominator of the Gaussian moment positive under both endpoints.
    bound=1.e7 if high.max()<=1 else min(1.e7,.999999/(high.max()-1.))
    def moment(x,t):
        z=x-1.
        return -.5*dof*(t*np.log1p(z)+np.log1p(-t*z))
    def logpower(log_t):
        t=np.exp(log_t)
        return (np.maximum(moment(low,t),moment(high,t)).sum()+t*np.log(SIZE))/(1+t)
    fit=minimize_scalar(logpower,bounds=(-10.,np.log(bound)),method='bounded')
    assert fit.success
    d=np.maximum(component(e1,dof),component(e2,dof)).sum()
    return (d,binary_upper(d),np.exp(fit.fun),1+np.exp(fit.x))


def run(prefix):
    with np.load(prefix+'_sky.npz') as sky:
        nu=2.*sky['ell']+1
        alphas=sky['alpha']
        f=sky['ratios']
        g=sky['trial']
        lows=f[1:]/g
        highs=f[:-1]/g
    with np.load(prefix+'_bench.npz') as examples:
        data=[]
        for a,t,r,analytic in zip(examples['alpha'],examples['ratios'],examples['trial'],examples['analytic']):
            data.append([a,*ceiling(t/r,t/r,nu),*ceiling(t/analytic,t/analytic,nu)])
    np.savetxt(prefix+'_pointwise.csv',data,delimiter=',',header='alpha,D,binary,moment,s,analytic_D,analytic_binary,analytic_moment,analytic_s',comments='')
    results=np.array([ceiling(lo,hi,nu) for lo,hi in zip(lows,highs)])
    np.savetxt(prefix+'_ceilings.csv',np.c_[alphas[:-1],alphas[1:],results],delimiter=',',header='alpha_low,alpha_high,D,binary,moment,s',comments='')
    i=np.argmax(results[:,2])
    print(prefix,'max KL, binary, moment, and t+1 at worst bin',np.max(results[:,:3],axis=0),results[i,3],alphas[i:i+2])
    print('at 50% reference threshold',data[5])


if __name__=='__main__':
    for prefix in sys.argv[1:] or ['baseline']:
        run(prefix)
