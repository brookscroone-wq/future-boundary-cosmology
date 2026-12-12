"""Independent finite Fourier majorant for power in the stored Gaussian model.

The default uses ball arithmetic throughout the final inequality. NumPy is used for
choosing trial parameters. Re-evaluation of any admissible parameters gives an
upper bound, so optimizing those choices need not be certified. See README.md.
"""
from pathlib import Path
import argparse,csv
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from flint import arb, acb, ctx

P0=ndtr(-3.)

def enlarged(data,label,i):
    lo=data[label+'_lo'][i]; hi=data[label+'_hi'][i]; nu=data['nu']
    assert np.all(lo<=hi)
    x=np.r_[lo[lo<0],hi[hi>0]]
    n=np.r_[nu[lo<0],nu[hi>0]]
    # Merge identical independent chi-square blocks.
    unique,inv=np.unique(x,return_inverse=True)
    counts=np.zeros(len(unique),dtype=np.int64)
    np.add.at(counts,inv,n)
    return unique,counts

def choose_moment(d,n):
    def objective(logt):
        t=np.exp(logt)
        lm=-.5*n@(t*np.log1p(d)+np.log1p(-t*d))
        return (t*np.log(P0)+lm)/(1+t)
    cap=.9999/max(1e-9,d.max())
    result=minimize_scalar(objective,method='bounded',bounds=(-8,np.log(cap)))
    return float(np.exp(result.x)),float(np.exp(result.fun))

def choose_fourier(d,n,K):
    w=d/(1+d)
    sd=np.sqrt(.5*n@(w**2))
    mu=.5*n@(w-np.log1p(d))
    t=min(1/sd,.65/max(1.e-10,d.max()))
    period=36/t
    u=2*np.pi*np.arange(K+1)/period
    s=t+1j*u
    logmom=-.5*(s*(n@np.log1p(d)) + np.log(1-s[:,None]*d)@n)
    z=np.exp(logmom)/(s*(1+s))
    z[1:]*=2.
    tail=2*(period/(2*np.pi))**2*np.exp(logmom[-1].real)/K
    def obj(x):
        y=mu+x*sd
        return P0*np.exp(y)+np.exp(-t*y)/period*(np.real(z@np.exp(-1j*u*y))+tail)
    result=minimize_scalar(obj,bounds=(1,6),method='bounded',options={'xatol':1.e-9})
    return t,period,float(mu+result.x*sd),float(result.fun)

def checked(pair,multiplicities,den,cut,K):
    d=pair/den
    tau,trial=choose_moment(d,multiplicities)
    h=[int(v) for v in multiplicities]
    b=[arb(int(j))/den for j in pair]
    p=(arb(3)/arb(2).sqrt()).erfc()/2
    hlog=sum(j*x.log1p() for j,x in zip(h,b))
    if trial<cut:
        t=arb(tau)
        assert max(pair)*tau<den and t>0
        assert 1-t*b[-1]>0
        lm=-(t*hlog+sum(j*(-t*x).log1p() for j,x in zip(h,b)))/2
        return 'moment',trial,((lm+t*p.log())/(1+t)).exp(),0.,tau,None,None
    t,A,y,trial=choose_fourier(d,multiplicities,K)
    t=arb(float(t));A=arb(float(A));y=arb(float(y))
    assert t>0 and A>0 and 1-t*b[-1]>0
    omega=2*arb.pi()/A
    acc=arb(0)
    for m in range(K+1):
        u=omega*m
        v=acb(t,u)
        # Every 1-v*delta lies strictly in the right half-plane.
        logM=-(v*hlog+sum(j*(-v*x).log1p() for j,x in zip(h,b)))/2
        term=(logM-acb(0,u*y)).exp()/(v*(1+v))
        acc+=term.real*(2 if m else 1)
    tail=2*logM.real.exp()/(K*omega**2)
    factor=(-t*y).exp()/A
    upper=p*y.exp()+(acc+tail)*factor
    return 'periodic',trial,upper,float((factor*tail).upper()),float(t),float(A),float(y)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--brackets',type=Path,default=Path('brackets.npz'))
    ap.add_argument('--out',type=Path,default=Path('bounds.csv'))
    ap.add_argument('--prec',type=int,default=96)
    ap.add_argument('--terms',type=int,default=128)
    ap.add_argument('--last',type=int,default=1024)
    args=ap.parse_args()
    ctx.prec=args.prec
    with np.load(args.brackets) as f:data={k:f[k] for k in f}
    nu=data['nu'];grid=data['grid']
    assert np.array_equal(nu,np.repeat(np.arange(5,402,2),3))
    assert len(grid)==1025 and np.all(np.diff(grid)>0) and grid[0]==1 and grid[-1]==1.e8
    assert args.terms>0 and 0<args.last<=1024
    with args.out.open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['data','index','alpha_lower','alpha_upper','qc','method','floating_trial','upper_rounded_up','tail_bound_approx','t','period','log_c'])
        for label,knee,limit,cut in [('joint','knees','0.0032',.003145),('isolated','oracle_knees','0.092',.0914)]:
            maximum=0.
            counter=0
            for i in range(1024-args.last,1024):
                pair,freq=enlarged(data,label,i)
                method,trial,upper,tail,t,A,y=checked(pair,freq,int(data['denominator']),cut,args.terms)
                # Explicit outward rounding before storing a human-readable ceiling.
                rounded=(int(float(upper.upper())*10**12)+1+1)
                assert upper<arb(rounded)/(10**12)
                if not upper<arb(limit):raise ArithmeticError((label,i,upper,trial))
                value=rounded/(10**12)
                writer.writerow([label,i,grid[i],grid[i+1],data[knee][i],method,trial,f'{value:.12f}',tail,t,A,y])
                if value>maximum:maximum=value;where=i
                counter+=int(method=='periodic')
                if i%128==127:print(label,i,'max',maximum,'at',where,'Fourier',counter,flush=True)
            print(label,'limit passed',maximum,where,counter,flush=True)
if __name__=='__main__':main()

