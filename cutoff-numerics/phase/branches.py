"""Canonical tensor branch in dust+vacuum and radiation+vacuum backgrounds.

Only NumPy/SciPy needed. All wave numbers dimensionless. A subscript N denotes
a log-scale-factor derivative, prime denotes dimensionless conformal time.
"""
import argparse
import csv
import json
import numpy as np
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp, quad, cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar, brentq
from scipy.special import ndtr
from pathlib import Path

DUST=(27/64)**(1/6)
BENCH=17011.2230021
SAMPLES=(1,100,1e4,BENCH,1e5,1e6,1e8)

def background(x,rad=False):
    """Conformal Hubble rate, U and U'."""
    v=np.sqrt(x**4+(1. if rad else x))
    U=2*x**2 if rad else 2*x**2+0.5/x
    Up=4*x*v if rad else (4*x-0.5/x**2)*v
    return v/x,U,Up

def state(x,k,rad=False):
    """Canonical u = amplitude * exp(i Phi_remaining) and u'/u."""
    H,U,Up=background(x,rad)
    B=k*k+.5*U
    R=np.sqrt(k**6+(k*k if rad else 27./64.))
    return np.sqrt(B/(2*R)), Up/(4*B)-1j*R/B

def shape(k,rad=False):
    return k**3/np.sqrt(k**6+(k*k if rad else 27./64.))

def phase_after(k,x,rad=False):
    """Integrate -phase derivative from x to infinity using y=1/x."""
    r=np.sqrt(k**6+(k*k if rad else 27./64.))
    def integrand(y):
        return r*y*y/((k*k*y*y+1.+(0. if rad else .25*y**3))*np.sqrt(1.+y**(4 if rad else 3)))
    return quad(integrand,0,1./x,epsabs=1.e-12,epsrel=2.e-13)[0]

def initial_ode(testrows):
    """Propagate h=u/x, avoiding the growing canonical mode at late times."""
    for rad in [False,True]:
        for k in [.01,.05,.1,.5,1.,2.,5.,10.,30.]:
            for xi in [.05,.25,1.]:
                amp,logder=state(xi,k,rad)
                H=background(xi,rad)[0]
                h=amp/xi
                hN=h*(logder/H-1)
                n=4 if rad else 3
                def rhs(N,y):
                    x=np.exp(N)
                    hh=x*x+x**(2-n)
                    return [y[1],-(3.-.5*n/(1+x**n))*y[1]-k*k/hh*y[0]]
                sol=solve_ivp(rhs,(np.log(xi),18.),np.array([h,hN]),method='DOP853',atol=1.e-14,rtol=2.e-12)
                assert sol.success
                end=sol.y[0,-1]
                phase=phase_after(k,xi,rad)
                z=shape(k,rad)
                rel=abs(2*k**3*abs(end)**2/z-1.)
                err=abs(end/np.sqrt(z/(2*k**3))-np.exp(-1j*phase))
                testrows.append([int(rad),k,xi,rel,err,abs(-2*(amp**2)*logder.imag-1)])
    return np.max(np.array(testrows)[:,3:],axis=0).tolist()

def write_csv(path,header,rows):
    with open(path,'w',newline='') as f:
        out=csv.writer(f)
        out.writerow(header.split(','))
        out.writerows(rows)

def energy(qt,x,qmin=.01,qmax=20.,r=.01,As=2.1e-9):
    """Unsubtracted finite-band energy of two canonical scalar analogues. No claim
    of a renormalized stress tensor or gauge-invariant superhorizon GW density."""
    H=background(x)[0]
    def spectral(logk):
        k=np.exp(logk)
        amp,ld=state(x,k)
        return k**3*amp**2*(abs(ld-H)**2+k*k)
    integ=quad(spectral,np.log(qmin/qt),np.log(qmax/qt),epsabs=1.e-13,epsrel=1.e-10)[0]
    return r*As*integ/(12*x**4*(1+x**-3.))

def root_moments(k,lo,hi,steps):
    """Real and imaginary parts of the complex state in the late real phase.
    Smear the physical energy per cosmic time in a compact C-infinity window."""
    N=np.linspace(np.log(lo),np.log(hi),steps+1)
    x=np.exp(N)
    ss=np.linspace(-1.,1.,steps+1)
    H=background(x)[0]
    wt=np.zeros_like(ss)
    wt[1:-1]=np.exp(-2./(1.-ss[1:-1]**2))/(H[1:-1]*x[1:-1]**3)
    amp,ld=state(x,k[:,None])
    freq=-ld.imag
    # Integrate from late edge to infinity via reciprocal x, then back into window.
    node,w=roots_legendre(200)
    y=(1.+node)/(2*hi)
    r=np.sqrt(k[:,None]**6+27./64.)
    leave=np.sum(r*y*y/((k[:,None]**2*y*y+1.+.25*y**3)*np.sqrt(1.+y**3))*w,axis=1)/(2*hi)
    phi=cumulative_simpson(freq/H,x=N,axis=1,initial=0.)
    phi=(phi[:,-1]+leave)[:,None]-phi
    u=amp*np.exp(1j*phi)
    d=u*(ld-H)
    # Real 2x2 Gram matrix of the derivative and gradient parts. Positive.
    e11=(d.real**2+(k[:,None]*u.real)**2)@wt
    e22=(d.imag**2+(k[:,None]*u.imag)**2)@wt
    e12=(d.real*d.imag+(k[:,None]**2)*u.real*u.imag)@wt
    det=e11*e22-e12**2
    assert np.all(det>0)
    return shape(k)*e22/np.sqrt(det)

def low_energy(lo,hi,fine):
    # At large k the smeared correction rapidly tends to zero. Keep the exact
    # branch beyond a tested numerical cutoff and report its splice accuracy.
    k=np.unique(np.r_[np.geomspace(.00015,2.,401 if fine else 241),np.arange(2,121 if fine else 81,.015 if fine else .03)])
    val=np.concatenate([root_moments(chunk,lo,hi,1024 if fine else 512) for chunk in np.array_split(k,1+len(k)//100)])
    fit=CubicSpline(np.log(k),np.log(val/shape(k)))
    return (lambda u:shape(u)*np.exp(np.where(u<=k[-1],fit(np.log(u)),0.))),float(np.max(abs(val[-100:]/shape(k[-100:])-1)))

def sky(angular,terminal,order):
    data=np.load(angular)
    logged=np.log(data['q'])
    ell=data['ell']
    use=ell<=200
    ell=ell[use]
    qt,tt=np.loadtxt(terminal,delimiter=',',skiprows=1).T
    fit=CubicSpline(qt,tt)
    roots=fit.roots(extrapolate=False)
    roots=roots[(roots>data['q'][0])&(roots<100.)]
    soft=1.e-4/np.abs(fit(roots,1))
    breaks=[data['q'],roots,np.arange(.02,100.01,.06),np.array([100.])]
    for factor in 2.**np.arange(-1.,16.):
        z=soft*factor
        mask=z<.5
        breaks+=[roots[mask]+z[mask],roots[mask]-z[mask]]
    edge=np.unique(np.concatenate(breaks))
    edge=np.log(edge[(edge>=data['q'][0])&(edge<=data['q'][-1])])
    half=.5*np.diff(edge)
    nodes,w=roots_legendre(order)
    x=(edge[:-1,None]+half[:,None]*(1+nodes)).ravel()
    wt=(half[:,None]*w).ravel()
    q=np.exp(x)
    t2=np.where(q<100.,fit(q)**2,0.)
    W=np.empty((len(ell),len(x)))
    delta=data['delta'][use]
    for i in range(0,len(ell),8):
        f=CubicSpline(logged,delta[i:i+8],axis=-1)
        arr=f(x)**2*wt
        W[i:i+8]=arr/arr.sum(axis=-1,keepdims=True)
    return ell,q,W,t2

def cost(y,nu):
    return .5*np.sum(nu*((y-1)-np.log(y)))

def law(weights,nu):
    """CDF of a signed chi-square sum by characteristic function inversion."""
    mean=weights@nu
    std=np.sqrt(2*(weights**2@nu))
    w=weights/std
    def cdf(z):
        def integ(t):
            h=2*t*w
            return np.exp(-.25*(np.log1p(h*h)@nu))*np.sin(.5*((np.arctan(h)-h)@nu)-z*t)/t
        val,err=quad(integ,0,np.inf,epsabs=1.e-10,epsrel=1.e-10,limit=500)
        if err>2.e-7:raise ValueError('inversion uncertainty')
        return .5-val/np.pi
    return cdf,mean,std

def power(y,nu):
    Q,a,b=law(1./y-1.,nu)
    P,c,d=law(1.-y,nu)
    z=brentq(lambda z:Q(z)-ndtr(-3),-7.,0.)
    answer=P((a+b*z-c)/d)
    if not -1e-8<=answer<=1+1e-8:raise ValueError("CDF range")
    return float(np.clip(answer,0.,1.))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angular',default='../inputs/future-boundary-tests/angular_final.npz')
    p.add_argument('--terminal',default='../inputs/future-boundary-tests/sky/stress_transfer.csv')
    p.add_argument('--fine',action='store_true')
    args=p.parse_args()
    prefix='refined' if args.fine else 'baseline'
    rows=[]
    checks={'ODE_max_errors_[power,mode,Wronskian]':initial_ode(rows)}
    write_csv(prefix+'_ode.csv','rad,kappa,x_i,power_error,mode_error,Wronskian_error',rows)
    print('ODE',checks,flush=True)
    ell,q,W,t2=sky(args.angular,args.terminal,6 if args.fine else 4)
    nu=2.*ell+1.
    curves=[('dust_invariant',shape),('radiation_invariant',lambda x:shape(x,True))]
    checks.update({'n_q':len(q),'angular':Path(args.angular).name,'SLE_splice':{}})
    for lower,upper in [(.05,.2),(.25,1.),(.5,2.),(1.,4.)]:
        fun,splice=low_energy(lower,upper,args.fine)
        lab=f'dust_SLE_{lower}_{upper}'
        curves.append((lab,fun))
        checks['SLE_splice'][lab]=splice
        print(lab,splice,flush=True)
    cgrid=np.geomspace(q[0],q[-1],8001)
    idx=np.rint(np.log(q/q[0])/np.log(q[-1]/q[0])*(len(cgrid)-1)).astype(int)
    cm=np.array([np.bincount(idx,weights=r,minlength=len(cgrid)) for r in W])
    results=[]
    fixed=[]
    for alpha in SAMPLES:
        target=W@(1./(1.+alpha*t2))
        for tag,func in curves:
            def obj(x,full=False):
                u=(W@func(q/np.exp(x))) if full else (cm@func(cgrid/np.exp(x)))
                return cost(target/u,nu)
            grid=np.linspace(np.log(.07),np.log(60.),67)
            i=np.argmin([obj(z) for z in grid])
            res=minimize_scalar(obj,bounds=(grid[max(0,i-1)],grid[min(i+1,len(grid)-1)]),method='bounded')
            refine=minimize_scalar(lambda x:obj(x,True),bounds=(res.x-.002,res.x+.002),method='bounded',options={'xatol':1e-11})
            assert refine.success
            scale=np.exp(refine.x)
            if tag=='dust_invariant': dustScale=scale
            if alpha==BENCH:
                here=W@func(q/dustScale)
                fixed.append([tag,alpha,dustScale,here[0],target[0],cost(target/here,nu),power(target/here,nu)])
            model=W@func(q/scale)
            ratio=target/model
            pmax=power(ratio,nu)
            results.append([tag,alpha,scale,model[0],target[0],cost(target,nu),cost(ratio,nu),pmax,np.max(np.abs(ratio-1))])
            if alpha==BENCH:
                print('benchmark',results[-1],flush=True)
                if tag=='dust_invariant':
                    checks['qt_B']=scale
                    checks['qc_B']=scale*DUST
                    checks['max_k_over_aH_for_q1']=1./(scale*np.sqrt(3.)/2.**(1./3.))
    write_csv(prefix+'_fixed.csv','model,alpha,q_transition,F2_comparator,F2_target,D_vs_model,optimal_pair_power',fixed)
    write_csv(prefix+'_fits.csv','model,alpha,q_transition,F2_comparator,F2_target,D_vs_flat,D_vs_model,optimal_pair_power,max_rel_gap',results)
    qt=checks['qt_B']
    rows=[]
    for x in [.001,.01,.03,.05,.10,.25,.5,.793700526,1.,2.,5.]:
        rows.append([x,qt*background(x)[0],np.sqrt(np.pi**2*.01*2.1e-9/2.*(1+x**-3)),energy(qt,x),energy(qt,x,.00001,20.),energy(qt,x,.01,100.)])
    write_csv(prefix+'_energy.csv','x,aH_over_H0,H_over_Mpl,band_001_20,band_000001_20,band_001_100',rows)
    grid=np.geomspace(.005,50.,512)
    write_csv(prefix+'_shapes.csv',','.join(['kappa']+[tag for tag,fun in curves]),np.column_stack([grid]+[fun(grid) for tag,fun in curves]))
    Path(prefix+'_checks.json').write_text(json.dumps(checks,indent=2)+'\n')

if __name__=='__main__':main()
