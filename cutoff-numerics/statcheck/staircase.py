"""Independent Gaussian power audit for two clipped score tests.
Use from any path with --core pointing at the directory containing shared.npz
and refined.npz.  No previous inference routines or external downloads needed.
Power, size and their bounds are proportions. Fourier estimates include a
truncation/periodization diagnostic, not an interval-arithmetic proof.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv, argparse
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

SIZE=float(ndtr(-3))
def write(filename,rows):
    with filename.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

class Fourier:
    """CDF by periodizing a step. Y=(sum w chi^2 - mean)/sd. For |z|<=10,
    the periodic indicator differs from 1(Y<z) only when |Y|>=T-10.
    Use a Chernoff bound at +/-1.5 and a decreasing modulus envelope
    to control both errors. The input covariance tables remain numerical.
    """
    def __init__(self,w,n,period_half=50.,tol=5.e-12):
        self.mean=float(w@n)
        self.sd=float(np.sqrt(2*(w*w)@n))
        mask=w!=0
        v=w[mask]/self.sd
        nu=n[mask]
        T=period_half
        wrap=0.
        for s in [1.5,-1.5]:
            assert np.max(2*s*v)<1
            wrap+=np.exp(-abs(s)*(T-10)-.5*(np.log1p(-2*s*v)+2*s*v)@nu)
        # |phi(t)| is log-concave in log t. The tail sum over all
        # m > M is bounded by an integral with power-law slope at M.
        M=127
        while True:
            a2=(2*np.pi*M/T*v)**2
            amp=np.exp(-.25*np.log1p(a2)@nu)
            slope=.5*(a2/(1+a2))@nu
            tail=2*amp/(np.pi*slope)
            if tail+wrap<tol:break
            M=2*M+1
            if M>32767:raise ArithmeticError((wrap,tail))
        m=np.arange(1,M+1,2)
        self.error=tail+wrap
        u=m*np.pi/T
        a=2*u[:,None]*v
        self.u=u
        self.phase=.5*(np.arctan(a)-a)@nu
        self.amp=2*np.exp(-.25*np.log1p(a*a)@nu)/(np.pi*m)
    def cdf_z(self,z):
        assert np.max(np.abs(z))<=10
        if np.isscalar(z):
            return .5-np.sin(self.phase-self.u*z)@self.amp
        return .5-np.sin(self.phase[None,:]-z[:,None]*self.u)@self.amp
    def cumulative(self,cut,enlarge):
        z=(cut-self.mean)/self.sd
        p=self.cdf_z(np.clip(z,-10.,10.))
        if enlarge:
            p=np.where(z>10.,1.,p+1.e-9)
        else:
            assert np.max(np.abs(z))<=10.
        return np.clip(p,0.,1.)

def ch(c):
    x=c[..., [0,3,3,1]]
    return x.reshape(*x.shape[:-1],2,2)

def whiten(a,b):
    f=np.linalg.inv(np.linalg.cholesky(ch(b)))
    w=f@ch(a)@f.swapaxes(-2,-1)
    ratios,V=np.linalg.eigh(w)
    return ratios,V.swapaxes(-2,-1)@f

def simple(target,null,n,T):
    # Full simple-vs-simple experiment to ell=200.
    ratios,_=whiten(target,null)
    ratios=np.c_[ratios,target[:,2]/null[:,2]].ravel()
    n=np.repeat(n,3)
    P=Fourier(1-ratios,n,T)
    Q=Fourier((1-ratios)/ratios,n,T)
    z=brentq(lambda z:Q.cdf_z(z)-SIZE,-10.,0.)
    cut=Q.mean+z*Q.sd
    return P.cdf_z((cut-P.mean)/P.sd),max(P.error,Q.error)

def scores(target,null,pivot):
    beta=np.maximum(1/target[:,2]-1/null[pivot,:,2],0.)
    ratios,W=whiten(target,null[pivot])
    W*=np.sqrt(np.maximum(1.-1./ratios,0.))[:,:,None]
    def coefficients(c):
        b=c[...,2]*beta
        te=np.maximum(np.linalg.eigvalsh(W@ch(c)@W.swapaxes(-2,-1)),0.)
        return b,-te.reshape(*b.shape[:-1],-1)
    return coefficients(target),coefficients(null)

def evaluate(target,null,knees,n,pivot,params,T):
    n=n[:29]
    nt=np.repeat(n,2)
    (b0,t0),(b,t)=scores(target[:29],null[:,:29],pivot)
    P=Fourier(b0,n,T); Q=Fourier(t0,nt,T)
    err=max(P.error,Q.error)
    floor,a,slope=params
    x=-2.+np.arange(211)/40.
    y=np.maximum(floor,a+slope*x)
    u=P.mean+P.sd*x
    v=Q.mean-Q.sd*y
    # t coefficients pertain to -V. No subtraction in the TE tail.
    def rejection(F,G,last=False,target=False):
        # Upward CDF padding is conservative for the monotone rule.
        bx=np.ones_like(x) if last else np.maximum.accumulate(F.cumulative(u,not target))
        ty=np.minimum.accumulate(G.cumulative(v,not target))
        return float(np.diff(bx,prepend=0.)@ty)
    assert u[0]>0
    power=rejection(P,Q,target=True)
    rows=[]
    for i,k in enumerate(knees):
        G=Fourier(t[i],nt,T)
        upper=i==len(knees)-1
        F=G if upper else Fourier(b[i+1],n,T)
        size=rejection(F,G,last=upper)
        err=max(err,F.error,G.error)
        rows.append(dict(lo=k,hi=np.inf if upper else knees[i+1],size_bound=size))
    worst=max(rows,key=lambda r:r['size_bound'])
    summary=dict(b_pivot=knees[pivot],mu_U=P.mean,sd_U=P.sd,mu_V=-Q.mean,sd_V=Q.sd,
                 b_lo=worst['lo'],b_hi=worst['hi'],size_bound=worst['size_bound'],
                 power=power,max_truncation_bound=err)
    return summary,rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--core',type=Path,default=Path('../core'))
    p.add_argument('--out',type=Path,default=Path('.'))
    p.add_argument('--half-period',type=float,default=50.)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results=[]; bounds=[]
    for tag in ['shared','refined']:
        d=dict(np.load(args.core/(tag+'.npz')))
        s=d['gs']; t=d['gt']; knees=d['knee']
        ell=d['ell']; assert np.array_equal(ell,np.arange(2,201))
        n=2*ell+1
        target=s[0]+d['f'][np.flatnonzero(d['alpha']==1.e5).item()]
        for h in [0.,.48,.485,.486]:
            i=np.argmin(abs(knees-(4. if h==0 else 3.47)))
            null=(1-h)*s[0]+h*s[i]+t[i]
            r,e=simple(target,null,n,args.half_period)
            bounds.append(dict(grid=tag,h=h,b=knees[i],pair_upper=r,truncation_bound=e))
            print(tag,h,'upper',r,flush=True)
            assert r<.5
        for h,params in [(.50,(-.70,-.09,.37)),(.495,(-.65,-.06,.368))]:
            j=np.argmin(abs(knees-3.45))
            null=(1-h)*s[0]+h*s+t
            result,rows=evaluate(target,null,knees,n,j,params,args.half_period)
            print(tag,h,'lower',result['power'],'size',result['size_bound'],flush=True)
            results.append(dict(grid=tag,h=h,floor=params[0],a=params[1],slope=params[2],**result))
            write(args.out/(tag+'_'+str(h)+'_staircase_cells.csv'),rows)
            assert result['power']>.50 and result['size_bound']<SIZE
    write(args.out/'staircase.csv',results)
    write(args.out/'pair.csv',bounds)
if __name__=='__main__':main()
