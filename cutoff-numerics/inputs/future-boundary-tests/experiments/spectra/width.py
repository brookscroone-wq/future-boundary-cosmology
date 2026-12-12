"""Test alternative widths for the initial turnover without changing its IR slope."""
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from projection import Projection
from envelope import component
from pairwise import pair_power

def main(tag,angular,order):
    grid=Projection(angular,'stress_transfer.csv',order=order,cutoff=100.)
    data=np.load(tag+'_bench.npz')
    nu=2.*data['ell']+1.
    z=grid.full_logq
    weights=grid.full_weight[:len(nu)]
    centers=np.linspace(z.min(),z.max(),4500)
    ii=np.rint((z-z.min())/(z.max()-z.min())*(len(centers)-1)).astype(int)
    compressed=np.array([np.bincount(ii,weights=row,minlength=len(centers)) for row in weights])
    out=[]
    for idx in [5,7,9]:
        target=data['ratios'][idx]
        for p in [2.,3.,4.,5.,6.,7.,8.,12.,30.]:
            def shape(x,coord):
                return np.exp((-3./p)*np.logaddexp(0.,p*(x-coord)))
            def cost(x):
                return component(target/(compressed@shape(x,centers)),nu).sum()
            x0=np.log(data['qc'][idx])
            best=minimize_scalar(cost,bounds=(x0-1.9,x0+1.9),method='bounded',options={'xatol':1e-10})
            assert best.success
            spec=weights@shape(best.x,z)
            ratio=target/spec
            out.append([data['alpha'][idx],p,np.exp(best.x),component(ratio,nu).sum(),pair_power(ratio,nu,order=72)])
    np.savetxt(tag+'_width.csv',out,delimiter=',',header='alpha,p,qc,KL,optimal_pair_power',comments='',fmt='%.12g')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag',default='baseline')
    ap.add_argument('--order',type=int,default=4)
    ap.add_argument('--angular',default='../../angular_final.npz')
    main(**vars(ap.parse_args()))
