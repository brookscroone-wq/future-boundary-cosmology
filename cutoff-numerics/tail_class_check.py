"""Independent check at q_U=8 using CLASS and a displaced Laplace contour.

Run in the supplement root with python tail_class_check.py. To regenerate
the small CLASS covariance data, first follow boltzmann/README.md for the
scalar3, fine and base grids, then pass --grids boltzmann/grids and
--save tail_class_moments.npz. The output gives bounds as probabilities.
The first column of results uses a constant tail, the second a q^-2 tail.
This check uses the same terminal response as the main experiment.
"""
import argparse
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.special import ndtr
from scipy.interpolate import CubicSpline
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from scipy.special import roots_legendre
from pathlib import Path
s=Path(__file__).resolve().parent
B=3.9865886514553526; qcut=8.; xi=2.3e-8
def invert(w,n):
    # Bromwich inversion using a positive shift on the negative variable
    mu=n@w; sd=np.sqrt(2*(w*w)@n)
    v=w/sd
    c=min(1.8,.36/max(1e-20,-min(v)))
    x,a=roots_legendre(24)
    u=(np.arange(75)[:,None]+(x+1)/2).reshape(-1)
    m=c+1j*u
    a=np.tile(a*.5/np.pi,75)
    h=2*np.outer(m,v)
    b=np.exp((h-np.log1p(h))@(.5*n))*a/m
    return mu,sd,lambda z: np.real(np.exp(m*z)@b)
def calc(T,L,H):
    def ratios(C):
        a=T[:,[0,3,3,1]].reshape(-1,2,2)
        b=C[:,[0,3,3,1]].reshape(-1,2,2)
        return np.column_stack([T[:,2]/C[:,2],np.array([eigvalsh(u,v) for u,v in zip(a,b)])]).ravel()
    lo=ratios(H)-1e-11
    hi=ratios(L)+1e-11
    nu=np.repeat(np.arange(5,402,2),3)
    assert (lo<hi).all()
    r=np.r_[lo[lo<1.],hi[hi>1.]]
    n=np.r_[nu[lo<1.],nu[hi>1.]]
    m0,d0,f0=invert(1/r-1,n)
    m1,d1,f1=invert(1-r,n)
    z=brentq(lambda z:f0(z)-ndtr(-3),-8.,0.)
    return f1((m0+z*d0-m1)/d1)
def cached(s):
    moments=np.load(s/'tail_moments.npz')['order10']
    S=np.load(s/'core/refined.npz')['gs'][0]
    T=S+moments[0]
    g=moments[1]
    mid=S+g+moments[5]
    for j in (6,7):
        bound=g*xi+.01*moments[j]
        p=calc(T,mid-bound,mid+bound)
        assert abs(p - {6:.16067159147682,7:.00176413696506}[j])<1.e-9
        print('CAMB', 'constant' if j==6 else 'decaying',p,flush=True)
def project(s,tag,path):
    Q=np.load(path/(tag+'.npz')); q=Q['q']; d=Q['delta']
    S=np.load(path/'scalar3.npz')['ref']
    assert np.array_equal(Q['ell'],np.arange(2,201))
    h=np.unique(np.r_[q,8.,np.arange(.01,10.,.005),np.arange(10.,100.,.04),100.])
    x,a=roots_legendre(7)
    k=(h[:-1,None]+(1+x)*np.diff(h)[:,None]/2).ravel()
    dk=(a*np.diff(h)[:,None]/2).ravel()
    g=(1+(B/k)**6)**-.5
    tr=CubicSpline(*np.loadtxt(s/'core/stress_transfer.csv',skiprows=1,delimiter=',').T)
    f=1/(1+1e5*np.where(k<100.,tr(k),0.)**2)
    mid=np.where(k<8,g,1)
    B1=xi*g+np.where(k<8.,0,.01)
    B2=xi*g+np.where(k<8.,0,.01*(8/k)**2)
    v=4*np.pi*2.1e-11*dk/k*np.stack([f,mid-B1,mid+B1,mid-B2,mid+B2])
    output=np.zeros((5,199,4))
    for j in range(0,199,8):
        sl=slice(j,j+8)
        a,b,c=CubicSpline(q,d[:,sl],axis=-1)(k)
        for m,r in enumerate((a*a,b*b,c*c,a*b)):
            output[:,sl,m]=v@r.T
    return output+S

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=s)
    p.add_argument('--grids',type=Path)
    p.add_argument('--save',type=Path)
    p.add_argument('--moments',type=Path,default=s/'tail_class_moments.npz')
    a=p.parse_args()
    cached(a.root)
    if a.grids:
        grids={tag:project(a.root,tag,a.grids) for tag in ('fine','base')}
        if a.save:
            np.savez_compressed(a.save,**grids)
    else:
        grids=dict(np.load(a.moments))
    for tag in ('fine','base'):
        T,U,V,W,Z=grids[tag]
        const=calc(T,U,V)
        decay=calc(T,W,Z)
        print('CLASS',tag,const,decay)
        assert const<.1607 and decay<.00177

if __name__=='__main__':
    main()
