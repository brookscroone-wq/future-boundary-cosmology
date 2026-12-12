"""Constructive smooth rivals, including interval bounds on Gaussian BB power.

The interval calculation is exact for given endpoint sky variances apart from
floating point and numerical propagation. Every smooth witness is evaluated
on the full CAMB quadrature. Interpolation only chooses the trial cutoff.
"""
import argparse
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import rel_entr, ndtr
from scipy.optimize import brentq
from projection import Projection

M = .315
L = 1 - M
C2 = (3 * M * np.sqrt(L) / 4)**2
SIZE = ndtr(-3.)
KEY = np.array([1.,4.,100.,1000.,1e4,17011.2230021,131409.22616,1.e6,1.e7,1.e8])


def binary_upper(d):
    if d>=-np.log(SIZE):
        return 1.
    if d<1.e-15:
        return SIZE
    return brentq(lambda p:rel_entr(p,SIZE)+rel_entr(1-p,1-SIZE)-d,SIZE,1.)


def component(ratio,nu):
    delta=ratio-1.
    return .5*nu*(delta-np.log1p(delta))


def project(grid, alpha, count):
    return 1.-(1.-1./(1.+alpha[:,None]*grid.T2[None,:])) @ grid.weights[:count].T


def rival(grid, qc, count, floor=0.):
    q6 = np.exp(6*grid.full_logq)
    smooth=(1.+qc[:,None]**6/(q6[None,:]+floor))**(-.5)
    return smooth @ grid.full_weight[:count].T


def choose_cutoffs(grid, alpha, target, nu):
    # Fast search only. Retain full weights for the final comparison.
    z=grid.full_logq
    centers=np.linspace(z.min(),z.max(),2500)
    ii=np.rint((z-z.min())/(z.max()-z.min())*(len(centers)-1)).astype(int)
    weights=np.array([np.bincount(ii, weights=row, minlength=len(centers))
                      for row in grid.full_weight[:len(nu)]])
    def fitted(sky, seed):
        def objective(x):
            g=weights @ ((1.+np.exp(6*(x-centers)))**(-.5))
            return component(sky/g,nu).sum()
        result=minimize_scalar(objective,bounds=(seed-1.8,seed+1.8), method='bounded',
                               options={'xatol':1.e-10})
        return np.exp(result.x)
    return np.array([fitted(t,np.log(C2*a)/6) for t,a in zip(target,alpha)])


def batched(func,params,block=32):
    return np.vstack([func(params[i:i+block]) for i in range(0,len(params),block)])


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def execute(angular,order,lmax,cells,tag,cutoff):
    grid=Projection(angular,'stress_transfer.csv',cutoff=cutoff,order=order)
    ell=grid.ell[grid.ell<=lmax]
    count=len(ell)
    nu=2*ell+1.
    print('Loaded',len(ell),'multipoles,',len(grid.logq),'low-q nodes.',flush=True)
    steps=np.linspace(0,8,cells+1)
    alpha=10.**steps
    a_mid=np.sqrt(alpha[1:]*alpha[:-1])
    anchor=10.**np.linspace(0,8,65)
    target=lambda a:project(grid,a,count)
    f=batched(target,alpha)
    centers=choose_cutoffs(grid,anchor,batched(target,anchor),nu)
    qc_trials=np.exp(np.interp(np.log(a_mid),np.log(anchor),np.log(centers)))
    trials=batched(lambda qc:rival(grid,qc,count),qc_trials)
    ldiv=component(f[:-1]/trials,nu)
    rdiv=component(f[1:]/trials,nu)
    bound=np.maximum(ldiv,rdiv).sum(axis=1)
    assert np.all(np.diff(f,axis=0)<=1.e-12)
    # Also enclose the analytic no-fit rival over every cell. Both numerator
    # and denominator decrease so cross endpoints bound the power ratio.
    theory_q=(C2*alpha)**(1./6)
    theory=batched(lambda qc:rival(grid,qc,count,.75*C2),theory_q)
    exact_bound=np.maximum(component(f[1:]/theory[:-1],nu),component(f[:-1]/theory[1:],nu)).sum(axis=1)
    exact_at_edges=component(f/theory,nu).sum(axis=1)
    print('max envelope:',bound.max(),binary_upper(bound.max()),'no-fit:',exact_at_edges.max(),exact_bound.max(),binary_upper(exact_bound.max()),flush=True)
    rows=[]
    for i,a in enumerate(a_mid):
        rows.append(dict(alpha_low=alpha[i],alpha_high=alpha[i+1],qc=qc_trials[i],
                        D_upper=bound[i],D_no_fit_upper=exact_bound[i]))
    write_csv(tag+'_intervals.csv',rows)
    np.savez_compressed(tag+'_sky.npz',ell=ell,alpha=alpha,ratios=f,trial=trials,qc=qc_trials)
    fc=batched(target,KEY)
    qc=choose_cutoffs(grid,KEY,fc,nu)
    smooth=rival(grid,qc,count)
    no_fit=rival(grid,(C2*KEY)**(1./6),count,.75*C2)
    rows=[]
    for i,a in enumerate(KEY):
        y=fc[i]
        g=smooth[i]
        d=component(y/g,nu).sum()
        dc=component(y/no_fit[i],nu).sum()
        row=dict(alpha=a,flat_KL=component(y,nu).sum(),qc=qc[i],smooth_KL=d,
                 power_ceiling=binary_upper(d),q_analytic=(C2*a)**(1./6),analytic_KL=dc,
                 analytic_power_ceiling=binary_upper(dc),max_relative_difference=max(abs(y/g-1)),
                 max_absolute_difference=max(abs(y-g)))
        rows.append(row)
        print(f'{a:.5g}: trial {qc[i]:.7g} D={d:.7g}  analytic {dc:.7g}',flush=True)
    write_csv(tag+'_examples.csv',rows)
    np.savez_compressed(tag+'_bench.npz',ell=ell,alpha=KEY,ratios=fc,trial=smooth,analytic=no_fit,qc=qc)
    summary=dict(intervals=cells,lmax=lmax,order=order,cutoff=cutoff,
                 angular_samples=len(np.load(angular)['q']),max_KL_bound=bound.max(),
                 max_power_bound=binary_upper(bound.max()),max_analytic_KL_bound=exact_bound.max(),
                 max_analytic_power_bound=binary_upper(exact_bound.max()),
                 max_analytic_KL_sampled=exact_at_edges.max())
    Path(tag+'_summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angular',required=True)
    parser.add_argument('--order',default=4,type=int)
    parser.add_argument('--lmax',default=200,type=int)
    parser.add_argument('--cells',default=512,type=int)
    parser.add_argument('--tag',default='baseline')
    parser.add_argument('--cutoff',default=100.,type=float)
    execute(**vars(parser.parse_args()))
