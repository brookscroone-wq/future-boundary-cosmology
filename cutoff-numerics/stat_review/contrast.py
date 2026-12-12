"""Construct a uniformly sized log-BB contrast for the whole smooth family."""
from pathlib import Path
import argparse, json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import polygamma,digamma,loggamma,ndtr
from scipy.optimize import minimize_scalar,brentq
from numpy.polynomial.legendre import leggauss
import sys

class Sky:
    def __init__(self,base,angular):
        sys.path.insert(0,str(base/'experiments/primary'))
        sys.dont_write_bytecode=True
        from joint import knots
        data=np.load(angular or base/'angular_final.npz')
        stress=CubicSpline(*np.loadtxt(base/'sky/stress_transfer.csv',skiprows=1,delimiter=',').T)
        z,wt,nlow=knots(data['q'],stress,100.,6,.06)
        self.kernels=np.empty((199,len(z)))
        for j in range(0,199,5):
            sl=slice(j,min(j+5,199))
            self.kernels[sl]=CubicSpline(np.log(data['q']),data['delta'][sl],axis=-1)(z)**2*wt
        self.kernels/=self.kernels.sum(axis=1,keepdims=True)
        self.t2=np.zeros(len(z))
        self.t2[:nlow]=stress(np.exp(z[:nlow]))**2
        self.v=np.exp(-6*z)
        self.ell=data['ell'][:199]
        self.h=self.ell+.5
        self.precision=1./np.sqrt(polygamma(1,self.h))
    def future(self,a):
        return np.log(self.kernels@(1/(1+a*self.t2)))
    def shape(self,t):
        return np.concatenate([np.log((1/np.sqrt(1+np.exp(6*t[i:i+64,None])*self.v))@self.kernels.T)
                               for i in range(0,len(t),64)])

def hull(sky,profile,f):
    """Minimum-norm point algorithm in sky coordinates with common amplitude removed."""
    p=sky.precision
    Y=(f-profile)*p
    Y-=(Y@p)[:,None]*p/np.dot(p,p)
    j=np.argmin(np.sum(Y**2,axis=1))
    support=np.array([j]);lam=np.ones(1)
    for _ in range(120):
        y=lam@Y[support]
        q=Y@y
        i=np.argmin(q)
        if y@y-q[i]<1e-11 or i in support:
            break
        support=np.r_[support,i]
        lam=np.r_[lam,0.]
        while True:
            D=Y[support[1:]]-Y[support[0]]
            z=np.linalg.lstsq(D.T,-Y[support[0]],rcond=1e-12)[0]
            bary=np.r_[1.-sum(z),z]
            if np.min(bary)>-1e-13:
                lam=bary
                break
            take=bary<0
            step=np.min(lam[take]/(lam[take]-bary[take]))
            lam+=(bary-lam)*step
            pos=lam>1e-13
            lam=lam[pos]
            support=support[pos]
    y=lam@Y[support]
    b=y*p
    b-=sum(b)*p**2/np.dot(p,p)
    b=b/np.linalg.norm(b/p)
    b[-1]=-sum(b[:-1])
    return b,support,lam,float(np.linalg.norm(y))

class Law:
    def __init__(self,b,h,T=40.,n=40):
        z,w=leggauss(n)
        u=(np.arange(int(T))[:,None]+.5+.5*z).ravel()
        weights=np.tile(.5*w,int(T))
        x=1j*u[:,None]*b[None,:]
        psi=(loggamma(h+x)-loggamma(h)-x*digamma(h)).sum(axis=1)
        self.values=np.exp(psi)*weights/(np.pi*u)
        self.u=u
    def survival(self,z):
        return .5+np.imag(self.values@np.exp(-1j*self.u*z))

def study(sky,a,t,curves,base):
    f=sky.future(a)
    b,support,lam,d=hull(sky,curves,f)
    print('Trial',a,d,'norm1',sum(abs(b)), 'support',np.exp(t[support]),lam,flush=True)
    # Evaluate the minimum of sum b(log F - log G) over the full continuum.
    # Linear interpolation error <= 4.5 * width^2 * sum|b|/8.
    C=4.5*sum(abs(b))/8
    val=(f-curves)@b
    minimum=val.min()
    low_tail=val[0]-.5*sum(abs(b))*np.log1p(np.exp(6*t[0])*sky.v.max())
    high_tail=val[-1]-.5*sum(abs(b))*np.log1p(np.exp(-6*t[-1])/sky.v.min())
    x=t[:-1];y=t[1:];lo=val[:-1];hi=val[1:]
    total=len(t)
    for j in range(14):
        bounds=np.minimum(lo,hi)-C*(y-x)**2
        take=bounds<minimum-1.e-6
        if not take.any():
            break
        x=x[take];y=y[take];lo=lo[take];hi=hi[take]
        mid=(x+y)/2
        total+=len(mid)
        v=(f-sky.shape(mid))@b
        minimum=min(minimum,v.min())
        x,y,lo,hi=np.r_[x,mid],np.r_[mid,y],np.r_[lo,v],np.r_[v,hi]
    gap=min(minimum-1.e-6,bounds.min(),low_tail,high_tail)
    test=Law(b,sky.h)
    check=Law(b,sky.h,T=80,n=72)
    cut=brentq(lambda z:test.survival(z)-ndtr(-3.),1.,8.)
    power=test.survival(cut-gap)
    print('lower',gap,'minimum',minimum,'tail',low_tail,high_tail,'power',power,flush=True)
    return b,dict(alpha=a,discrete_hull_distance=d,minimum_contrast=float(minimum),conservative_gap=float(gap),
                  lower_tail_gap=float(low_tail),upper_tail_gap=float(high_tail),nodes=int(total),
                  support=np.exp(t[support]).tolist(),weights=lam.tolist(),
                  cutoff=float(cut),size=float(ndtr(-3)),power=float(power),
                  double_check_size=float(check.survival(cut)),double_check_power=float(check.survival(cut-gap)),
                  target_location=float(f@b),threshold=float(f@b+cut-gap))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=Path('../inputs/future-boundary-tests'))
    ap.add_argument('--angular',type=Path,default=None)
    ap.add_argument('--prefix',type=str,default='contrast')
    args=ap.parse_args()
    s=Sky(args.base,args.angular)
    t=np.linspace(-8.,11.,1901)
    curves=s.shape(t)
    print('ready',flush=True)
    vals=[];weights=[s.ell]
    for a in (17011.2230021,1e6,1e8):
        b,r=study(s,a,t,curves,args.base)
        vals.append(r);weights.append(b)
    np.savetxt(args.prefix+'_weights.csv',np.column_stack(weights),delimiter=',',header='ell,17011,1e6,1e8',comments='')
    Path(args.prefix+'_results.json').write_text(json.dumps(vals,indent=2)+'\n')

