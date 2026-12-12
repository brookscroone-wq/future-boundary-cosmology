"""Local scalar linkage requirements. Use stored scalar grids in ../work.
The null obeys scalar deficit >= h times the tensor deficit on [lo,hi],
no scalar enhancement outside. The covariance-maximal allowed scalar
response suffices for the entire size check. This script uses only ell 2..30.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path('../boltzmann').resolve()))
from intersection import intersect,SIZE
def kernels(tag,name,order,sl=slice(0,29)):
    z=np.load(tag+'.npz')
    with np.load('../work/'+name+'.npz') as x:
        q,d,ref,cal=x['q'],x['delta'][:,sl],x['scalar'][sl],x['cal']
    ell=z['ell'][sl]
    d[1]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    edges=np.unique(np.log(np.r_[q,np.arange(q[0],70.,.05),.5,1.,1.5,2.,3.,4.,5.,6.,8.]))
    nodes,w=leggauss(order)
    step=np.diff(edges)[:,None]/2
    logs=(edges[:-1,None]+(1+nodes)*step).ravel()
    k=np.exp(logs)
    wt=cal*(w*step).ravel()*(k*67.4/299792.458/.05)**(-.035)
    t,e=CubicSpline(np.log(q),d,axis=-1)(logs)
    t*=np.sqrt(ref[:,0]/((t*t)@wt))[:,None]
    e*=np.sqrt(ref[:,1]/((e*e)@wt))[:,None]
    K=np.stack([t*t,e*e,np.zeros_like(t),t*e],axis=1)*wt
    gs0=K.sum(-1)
    target=gs0+z['f'][np.argmin(abs(z['alpha']-1e5)),sl]
    use=z['knee']<=6.
    b=z['knee'][use]
    gt=z['gt'][use,sl]
    def diff(lo,hi):
        mask=(k>lo)&(k<hi)
        resp=1.-1/np.sqrt(1+(b[:,None]/k[None,mask])**6)
        return (resp@K[:,:,mask].reshape(len(ell)*4,-1).T).reshape(len(b),len(ell),4)
    return gs0,target,b,gt,diff
def study():
    rows=[]
    for tag,name,order in [('shared','scalar',6),('refined','scalar3',8)]:
        g0,t,k,gt,diff=kernels(tag,name,order)
        for lo,hi in [(0,2),(0,3),(0,4),(.5,5),(1,3),(1,4),(1,5),(1,6),(1.5,4),(2,4),(2,6)]:
            dd=diff(lo,hi)
            for h,p,l in [(1.,2.34,.022),(.75,2.66,.0323),(.55,2.66,.025)]:
                pivot=np.argmin(abs(k-p))
                trial=intersect(t,g0+gt-h*dd,k,pivot,order=48)
                a=trial(l,l)
                if a['size_upper']>SIZE:
                    lower=SIZE
                    upper=l
                    for _ in range(10):
                        mid=(lower+upper)/2
                        if trial(mid,mid)['size_upper']<SIZE:lower=mid
                        else:upper=mid
                    a=trial(lower,lower)
                assert a['size_upper']<=SIZE
                rows.append(dict(grid=tag,q_low=lo,q_high=hi,h=h,**a))
                print(tag,lo,hi,h,round(a['power'],5),flush=True)
    with open('bands.csv','w') as f:
        cw=csv.DictWriter(f,fieldnames=rows[0].keys());cw.writeheader();cw.writerows(rows)
if __name__=='__main__':study()
